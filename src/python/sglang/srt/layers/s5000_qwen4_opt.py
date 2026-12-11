"""S5000 runtime optimizations for Qwen4-35B-A3B-NVFP4 on GPU 4.

Provides:
1. Rowwise FP8 `lm_head` quantization + `torch._scaled_mm` forward using
   `_mp31_fp8_block_gemm.so` (`mp31_quant_act_rowwise_bf16`) with static
   MUSA-graph-safe activation buffers (`512` rows).
2. Zero-sync active-expert NVFP4 -> BF16 dequantization + Triton `fused_experts`
   for large-`M` routed MoE (`M > XTS_NVFP4_GEMV_MAX_M`, pre-allocated `1.50 GiB`
   shared scratch to keep KV cache sizing deterministic and OOM-free).
3. Load-time BF16 -> NVFP4 quantization for MTP (`mtp.layers.0.mlp.experts`)
   plus `S5000MtpNvFp4MoEMethod` sharing small-`M` `v2` (`M <= 32`) and large-`M`
   dequant+Triton execution.
"""
from __future__ import annotations

import ctypes
import os
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import triton
import triton.language as tl

from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_experts
from sglang.srt.layers.moe.token_dispatcher import (
    StandardCombineInput,
    StandardDispatchOutput,
)
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.quantization.base_config import (
    FusedMoEMethodBase,
    LinearMethodBase,
)

_DEFAULT_SO_DIR = "/home/mccuseradmin/s5000/musa52_qwen4_so"

_FP8_BLOCK_LIB = None
_FP8_BLOCK_TRIED = False
_NVFP4_LIB = None
_NVFP4_TRIED = False
_QSA_PAGED_LIB = None
_QSA_PAGED_TRIED = False

# Shared per-device scratch for NVFP4 MoE large-M dequant, small-M activation buffer, and direct QSA decode.
_NVFP4_SCRATCH: Dict[Tuple[torch.device, int, int, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_NVFP4_ACT_BUF: Dict[Tuple[torch.device, int], torch.Tensor] = {}
_QSA_SCRATCH: Dict[Tuple[torch.device, int, int], Tuple[int, torch.Tensor, torch.Tensor]] = {}


def _stream_ptr(device: torch.device) -> int:
    stream = torch.musa.current_stream(device)
    return int(getattr(stream, "musa_stream", getattr(stream, "cuda_stream", 0)))


def _so_candidates(filename: str) -> Tuple[str, ...]:
    env_dir = os.environ.get("QFNMX_SO_DIR", "").strip()
    here = os.path.dirname(os.path.abspath(__file__))
    cands = []
    if env_dir:
        cands.append(os.path.join(env_dir, filename))
    cands.append(os.path.join(_DEFAULT_SO_DIR, filename))
    cands.append(os.path.join(here, filename))
    return tuple(cands)


def _get_fp8_block_lib():
    global _FP8_BLOCK_LIB, _FP8_BLOCK_TRIED
    if _FP8_BLOCK_TRIED:
        return _FP8_BLOCK_LIB
    _FP8_BLOCK_TRIED = True
    for path in _so_candidates("_mp31_fp8_block_gemm.so"):
        if os.path.exists(path):
            try:
                lib = ctypes.CDLL(path)
                lib.mp31_quant_act_rowwise_bf16.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_void_p,
                ]
                lib.mp31_quant_act_rowwise_bf16.restype = ctypes.c_int32
                _FP8_BLOCK_LIB = lib
                return lib
            except Exception as exc:
                print(f"[S5000_QWEN4_OPT] failed loading {path}: {exc}", flush=True)
    return None


def _get_nvfp4_lib():
    global _NVFP4_LIB, _NVFP4_TRIED
    if _NVFP4_TRIED:
        return _NVFP4_LIB
    _NVFP4_TRIED = True
    for path in _so_candidates("libmusa_nvfp4_moe.so"):
        if os.path.exists(path):
            try:
                lib = ctypes.CDLL(path)
                lib.musa_nvfp4_moe_forward.argtypes = [ctypes.c_uint64] * 12 + [ctypes.c_int32] * 6
                lib.musa_nvfp4_moe_forward.restype = ctypes.c_int32

                lib.musa_nvfp4_mark_active_experts.argtypes = [
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_uint64,
                    ctypes.c_int32,
                ]
                lib.musa_nvfp4_mark_active_experts.restype = ctypes.c_int32

                lib.musa_nvfp4_dequant_experts_bf16.argtypes = [
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_int32,
                ]
                lib.musa_nvfp4_dequant_experts_bf16.restype = ctypes.c_int32

                lib.musa_nvfp4_quant_mat.argtypes = [
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_uint64,
                    ctypes.c_float,
                    ctypes.c_int32,
                    ctypes.c_int32,
                ]
                lib.musa_nvfp4_quant_mat.restype = ctypes.c_int32
                _NVFP4_LIB = lib
                return lib
            except Exception as exc:
                print(f"[S5000_QWEN4_OPT] failed loading {path}: {exc}", flush=True)
    return None


class S5000RowwiseFp8LinearMethod(LinearMethodBase):
    """Rowwise FP8 E4M3 linear method backed by `mp31_quant_act_rowwise_bf16` + `_scaled_mm`."""

    def __init__(
        self,
        w_col: torch.Tensor,
        scale_b: torch.Tensor,
        max_scratch_m: int = 512,
    ) -> None:
        super().__init__()
        self.w_col = w_col
        self.scale_b = scale_b
        self.K = int(w_col.shape[0])
        self.N = int(w_col.shape[1])
        self._max_scratch_m = int(max_scratch_m)
        self._q_buf = torch.empty(
            (self._max_scratch_m, self.K),
            dtype=torch.float8_e4m3fn,
            device=w_col.device,
        )
        self._s_buf = torch.empty(
            (self._max_scratch_m, 1),
            dtype=torch.float32,
            device=w_col.device,
        )

    def create_weights(self, *args, **kwargs):
        return None

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        return None

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        orig_shape = x.shape
        if len(orig_shape) != 2:
            x2d = x.reshape(-1, orig_shape[-1])
        else:
            x2d = x
        M = int(x2d.shape[0])
        if M == 0:
            return torch.empty(
                (*orig_shape[:-1], self.N),
                dtype=torch.bfloat16,
                device=x.device,
            )

        if x2d.dtype != torch.bfloat16 or not x2d.is_contiguous():
            x2d = x2d.to(torch.bfloat16).contiguous()

        if M <= self._max_scratch_m:
            q_act = self._q_buf[:M]
            s_act = self._s_buf[:M]
        else:
            q_act = torch.empty((M, self.K), dtype=torch.float8_e4m3fn, device=x2d.device)
            s_act = torch.empty((M, 1), dtype=torch.float32, device=x2d.device)

        lib = _get_fp8_block_lib()
        rc = -1
        if lib is not None:
            rc = int(
                lib.mp31_quant_act_rowwise_bf16(
                    x2d.data_ptr(),
                    q_act.data_ptr(),
                    s_act.data_ptr(),
                    self.K,
                    M,
                    self.K,
                    _stream_ptr(x2d.device),
                )
            )
        if rc != 0:
            xf = x2d.float()
            sc = (xf.abs().amax(dim=1, keepdim=True) / 448.0).clamp(min=1e-8)
            s_act.copy_(sc)
            q_act.copy_((xf / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn))

        out = torch._scaled_mm(
            q_act,
            self.w_col,
            scale_a=s_act,
            scale_b=self.scale_b,
            out_dtype=torch.bfloat16,
        )
        if bias is not None:
            out = out + bias.to(torch.bfloat16)

        if len(orig_shape) != 2:
            return out.view(*orig_shape[:-1], self.N)
        return out


@torch.no_grad()
def quantize_lm_head_rowwise_fp8_s5000(head: Optional[nn.Module]) -> bool:
    """Quantize a BF16 `ParallelLMHead` one-shot into zero-duplicate Rowwise FP8."""
    if head is None or not hasattr(head, "weight"):
        return False
    w = head.weight
    if (
        w.dtype != torch.bfloat16
        or w.dim() != 2
        or not w.is_cuda
        or getattr(head, "_s5000_rowwise_fp8", False)
    ):
        return False

    N, K = int(w.shape[0]), int(w.shape[1])
    if N % 16 != 0 or K % 16 != 0:
        print(f"[S5000_QWEN4_OPT] skip lm_head FP8: shape=({N}, {K}) not 16-aligned", flush=True)
        return False

    device = w.device
    w_src = w.detach()
    w_col = torch.empty((K, N), dtype=torch.float8_e4m3fn, device=device)
    scale_b = torch.empty((1, N), dtype=torch.float32, device=device)

    chunk_rows = 32768
    for start in range(0, N, chunk_rows):
        end = min(start + chunk_rows, N)
        w_chunk = w_src[start:end].float()
        sc_chunk = (w_chunk.abs().amax(dim=1, keepdim=True) / 448.0).clamp(min=1e-8)
        q_chunk = (w_chunk / sc_chunk).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        w_col[:, start:end].copy_(q_chunk.t())
        scale_b[0, start:end].copy_(sc_chunk.squeeze(1))

    # Free original BF16 tensor cleanly; `w_col.t()` shares storage with `w_col`
    # while exposing standard `(N, K)` shape to shape assertions and MTP sharing.
    head.weight = nn.Parameter(w_col.t(), requires_grad=False)
    head._s5000_rowwise_fp8 = True
    head.quant_method = S5000RowwiseFp8LinearMethod(w_col, scale_b)
    del w_src
    print(
        f"[S5000_QWEN4_OPT] quantized lm_head ({N}, {K}) BF16 ({N * K * 2 / 1e9:.3f} GB) "
        f"-> Rowwise FP8 ({N * K / 1e9:.3f} GB)",
        flush=True,
    )
    return True


def ensure_nvfp4_large_m_scratch(
    device: torch.device,
    E: int,
    H: int,
    I: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return shared `(w13_bf16, w2_bf16, active_mask)` scratch on `device`."""
    key = (device, int(E), int(H), int(I))
    cached = _NVFP4_SCRATCH.get(key)
    if cached is None:
        w13_bf16 = torch.empty((E, 2 * I, H), dtype=torch.bfloat16, device=device)
        w2_bf16 = torch.empty((E, H, I), dtype=torch.bfloat16, device=device)
        active_mask = torch.empty((E,), dtype=torch.uint8, device=device)
        cached = (w13_bf16, w2_bf16, active_mask)
        _NVFP4_SCRATCH[key] = cached
    return cached


def _get_act_buf(device: torch.device, I: int, need_rows: int) -> torch.Tensor:
    key = (device, int(I))
    buf = _NVFP4_ACT_BUF.get(key)
    if buf is None or int(buf.shape[0]) < need_rows:
        buf = torch.empty((need_rows, I), dtype=torch.float32, device=device)
        _NVFP4_ACT_BUF[key] = buf
    return buf


def musa_nvfp4_large_m_forward(
    x: torch.Tensor,
    w13_u8: torch.Tensor,
    s13_u8: torch.Tensor,
    gs13_d: torch.Tensor,
    w2_u8: torch.Tensor,
    s2_u8: torch.Tensor,
    gs2_d: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    layer: nn.Module,
    router_logits: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Zero-sync active-expert NVFP4 -> BF16 dequant + Triton `fused_experts`."""
    M, H = int(x.shape[0]), int(x.shape[1])
    E = int(w13_u8.shape[0])
    I = int(w13_u8.shape[1]) // 2
    topk = int(topk_ids.shape[1])

    lib = _get_nvfp4_lib()
    if lib is None:
        raise RuntimeError("libmusa_nvfp4_moe.so not loaded for large-M NVFP4 MoE")

    w13_bf16, w2_bf16, active_mask = ensure_nvfp4_large_m_scratch(x.device, E, H, I)
    stream_ptr = _stream_ptr(x.device)
    ids_is_i64 = 1 if topk_ids.dtype == torch.int64 else 0

    rc = int(
        lib.musa_nvfp4_mark_active_experts(
            stream_ptr,
            topk_ids.data_ptr(),
            M * topk,
            ids_is_i64,
            active_mask.data_ptr(),
            E,
        )
    )
    if rc != 0:
        raise RuntimeError(f"musa_nvfp4_mark_active_experts failed rc={rc}")

    rc1 = int(
        lib.musa_nvfp4_dequant_experts_bf16(
            stream_ptr,
            w13_u8.data_ptr(),
            s13_u8.data_ptr(),
            gs13_d.data_ptr(),
            active_mask.data_ptr(),
            w13_bf16.data_ptr(),
            E,
            2 * I,
            H,
            2,
        )
    )
    rc2 = int(
        lib.musa_nvfp4_dequant_experts_bf16(
            stream_ptr,
            w2_u8.data_ptr(),
            s2_u8.data_ptr(),
            gs2_d.data_ptr(),
            active_mask.data_ptr(),
            w2_bf16.data_ptr(),
            E,
            H,
            I,
            1,
        )
    )
    if rc1 != 0 or rc2 != 0:
        raise RuntimeError(f"musa_nvfp4_dequant_experts_bf16 failed rc=({rc1}, {rc2})")

    cfg = getattr(layer, "_s5000_bf16_moe_cfg", None)
    if cfg is None or cfg.top_k != topk or cfg.num_experts != E:
        base_cfg = getattr(layer, "moe_runner_config", None)
        cfg = MoeRunnerConfig(
            num_experts=E,
            num_local_experts=E,
            hidden_size=H,
            intermediate_size_per_partition=I,
            layer_id=getattr(base_cfg, "layer_id", None),
            top_k=topk,
            params_dtype=torch.bfloat16,
            activation="silu",
            is_gated=True,
            inplace=False,
            no_combine=False,
            routed_scaling_factor=None,
            gate_up_interleaved=False,
        )
        layer._s5000_bf16_moe_cfg = cfg

    topk_out = StandardTopKOutput(
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        router_logits=router_logits,
    )
    return fused_experts(x, w13_bf16, w2_bf16, topk_out, cfg)


class S5000MtpNvFp4MoEMethod(FusedMoEMethodBase, nn.Module):
    """NVFP4 MoE method for MTP layer 0 (small-M native `v2`, large-M BF16 fused_experts)."""

    def __init__(self, moe_runner_config: MoeRunnerConfig) -> None:
        super().__init__()
        self.moe_runner_config = moe_runner_config
        self.runner = None

    def create_weights(self, *args, **kwargs):
        return None

    def create_moe_runner(self, layer: nn.Module, moe_runner_config: MoeRunnerConfig) -> None:
        self.moe_runner_config = moe_runner_config
        self.runner = None

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        return None

    def apply(
        self,
        layer: nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> StandardCombineInput:
        x = dispatch_output.hidden_states
        if x.numel() == 0 or x.shape[0] == 0:
            return StandardCombineInput(hidden_states=torch.empty_like(x))

        if x.dtype != torch.bfloat16 or not x.is_contiguous():
            x = x.to(torch.bfloat16).contiguous()

        topk_output = dispatch_output.topk_output
        topk_ids = topk_output.topk_ids
        topk_weights = topk_output.topk_weights
        if topk_ids.dtype not in (torch.int32, torch.int64):
            topk_ids = topk_ids.to(torch.int32)
        if not topk_ids.is_contiguous():
            topk_ids = topk_ids.contiguous()
        if topk_weights.dtype not in (torch.float32, torch.bfloat16):
            topk_weights = topk_weights.to(torch.float32)
        if not topk_weights.is_contiguous():
            topk_weights = topk_weights.contiguous()

        if (
            not getattr(layer, "should_fuse_routed_scaling_factor_in_topk", True)
            and (getattr(layer, "routed_scaling_factor", 1.0) or 1.0) != 1.0
        ):
            topk_weights = (topk_weights * float(layer.routed_scaling_factor)).contiguous()

        M, H = int(x.shape[0]), int(x.shape[1])
        I = int(layer.intermediate_size_per_partition)
        topk = int(topk_ids.shape[1])

        w13_u8 = layer.w13_weight.data
        s13_u8 = layer.w13_weight_scale.data
        gs13_d = layer.w13_weight_scale_2.data
        w2_u8 = layer.w2_weight.data
        s2_u8 = layer.w2_weight_scale.data
        gs2_d = layer.w2_weight_scale_2.data

        max_gemv_m = int(os.environ.get("XTS_NVFP4_GEMV_MAX_M", "32"))
        if M <= max_gemv_m:
            lib = _get_nvfp4_lib()
            if lib is None:
                raise RuntimeError("libmusa_nvfp4_moe.so not loaded for MTP small-M MoE")
            act_buf = _get_act_buf(x.device, I, max(M * topk, max_gemv_m * topk))
            out = torch.empty((M, H), dtype=torch.bfloat16, device=x.device)
            rc = int(
                lib.musa_nvfp4_moe_forward(
                    _stream_ptr(x.device),
                    x.data_ptr(),
                    w13_u8.data_ptr(),
                    s13_u8.data_ptr(),
                    gs13_d.data_ptr(),
                    w2_u8.data_ptr(),
                    s2_u8.data_ptr(),
                    gs2_d.data_ptr(),
                    topk_ids.data_ptr(),
                    topk_weights.data_ptr(),
                    act_buf.data_ptr(),
                    out.data_ptr(),
                    M,
                    H,
                    I,
                    topk | (int(w13_u8.shape[0]) << 16),
                    1 if topk_ids.dtype == torch.int64 else 0,
                    1 if topk_weights.dtype == torch.bfloat16 else 0,
                )
            )
            if rc != 0:
                raise RuntimeError(f"S5000MtpNvFp4MoEMethod musa_nvfp4_moe_forward failed rc={rc}")
            return StandardCombineInput(hidden_states=out)

        out = musa_nvfp4_large_m_forward(
            x,
            w13_u8,
            s13_u8,
            gs13_d,
            w2_u8,
            s2_u8,
            gs2_d,
            topk_ids,
            topk_weights,
            layer,
            router_logits=getattr(topk_output, "router_logits", None),
        )
        return StandardCombineInput(hidden_states=out)


@torch.no_grad()
def quantize_qwen4_target_s5000(model: nn.Module) -> None:
    """One-shot target optimization after `load_weights`: Rowwise FP8 `lm_head` + shared MoE scratch."""
    if os.environ.get("XTS_QWEN4_S5000_OPT", "0") != "1" or not torch.musa.is_available():
        return

    lm_ok = quantize_lm_head_rowwise_fp8_s5000(getattr(model, "lm_head", None))

    scratch_info = "none"
    for mod in model.modules():
        if isinstance(mod, FusedMoE) and hasattr(mod, "w13_weight"):
            w13 = mod.w13_weight.data
            if w13.dim() == 3:
                E = int(w13.shape[0])
                I = int(getattr(mod, "intermediate_size_per_partition", w13.shape[1] // 2))
                H = int(w13.shape[2]) * (2 if w13.dtype == torch.uint8 else 1)
                ensure_nvfp4_large_m_scratch(w13.device, E, H, I)
                scratch_gb = (E * 2 * I * H + E * H * I) * 2 / (1024**3)
                scratch_info = f"E={E},H={H},I={I} ({scratch_gb:.2f} GiB)"
                break

    # Pre-allocate shared flat QSA split-K scratch (~32 MiB) so graph capture never reallocates.
    _get_qsa_scratch(model.lm_head.weight.device if hasattr(model, "lm_head") and model.lm_head is not None else torch.device("musa:0"), 4096, 8, 256)
    torch.musa.empty_cache()
    print(
        f"[S5000_QWEN4_OPT] target optimized: lm_head_fp8={lm_ok}, moe_scratch={scratch_info}",
        flush=True,
    )


@torch.no_grad()
def quantize_qwen4_mtp_s5000(mtp_model: nn.Module) -> int:
    """Quantize BF16 MTP MoE experts (`mtp.layers.0.mlp.experts`) to ModelOpt NVFP4 on GPU."""
    if os.environ.get("XTS_QWEN4_S5000_OPT", "0") != "1" or not torch.musa.is_available():
        return 0

    lib = _get_nvfp4_lib()
    if lib is None:
        print("[S5000_QWEN4_OPT] skip mtp quant: libmusa_nvfp4_moe.so missing", flush=True)
        return 0

    n_quant = 0
    for name, mod in mtp_model.named_modules():
        if not isinstance(mod, FusedMoE):
            continue
        w13_param = getattr(mod, "w13_weight", None)
        w2_param = getattr(mod, "w2_weight", None)
        if (
            w13_param is None
            or w2_param is None
            or w13_param.dtype != torch.bfloat16
            or w2_param.dtype != torch.bfloat16
        ):
            continue

        w13_bf16 = w13_param.data.contiguous()
        w2_bf16 = w2_param.data.contiguous()
        E, two_I, H = int(w13_bf16.shape[0]), int(w13_bf16.shape[1]), int(w13_bf16.shape[2])
        I = two_I // 2
        if H % 32 != 0 or I % 32 != 0 or two_I != 2 * I:
            continue

        device = w13_bf16.device
        stream_ptr = _stream_ptr(device)

        gs_gate = (w13_bf16[:, :I, :].abs().amax(dim=(1, 2)).float() / (448.0 * 6.0)).clamp(min=1e-8)
        gs_up = (w13_bf16[:, I:, :].abs().amax(dim=(1, 2)).float() / (448.0 * 6.0)).clamp(min=1e-8)
        gs13_d = torch.stack([gs_gate, gs_up], dim=1).contiguous()
        gs2_d = (w2_bf16.abs().amax(dim=(1, 2)).float() / (448.0 * 6.0)).clamp(min=1e-8).contiguous()

        w13_u8 = torch.empty((E, 2 * I, H // 2), dtype=torch.uint8, device=device)
        s13_u8 = torch.empty((E, 2 * I, H // 16), dtype=torch.uint8, device=device)
        w2_u8 = torch.empty((E, H, I // 2), dtype=torch.uint8, device=device)
        s2_u8 = torch.empty((E, H, I // 16), dtype=torch.uint8, device=device)

        gs_gate_cpu = gs_gate.cpu().tolist()
        gs_up_cpu = gs_up.cpu().tolist()
        gs2_cpu = gs2_d.cpu().tolist()

        for e in range(E):
            rc1 = int(
                lib.musa_nvfp4_quant_mat(
                    stream_ptr,
                    w13_bf16[e, :I].data_ptr(),
                    w13_u8[e, :I].data_ptr(),
                    s13_u8[e, :I].data_ptr(),
                    float(gs_gate_cpu[e]),
                    I,
                    H,
                )
            )
            rc2 = int(
                lib.musa_nvfp4_quant_mat(
                    stream_ptr,
                    w13_bf16[e, I:].data_ptr(),
                    w13_u8[e, I:].data_ptr(),
                    s13_u8[e, I:].data_ptr(),
                    float(gs_up_cpu[e]),
                    I,
                    H,
                )
            )
            rc3 = int(
                lib.musa_nvfp4_quant_mat(
                    stream_ptr,
                    w2_bf16[e].data_ptr(),
                    w2_u8[e].data_ptr(),
                    s2_u8[e].data_ptr(),
                    float(gs2_cpu[e]),
                    H,
                    I,
                )
            )
            if rc1 != 0 or rc2 != 0 or rc3 != 0:
                raise RuntimeError(f"musa_nvfp4_quant_mat failed for expert {e}: rc=({rc1},{rc2},{rc3})")

        torch.musa.synchronize(device)
        bf16_bytes = w13_bf16.numel() * 2 + w2_bf16.numel() * 2
        fp4_bytes = w13_u8.numel() + s13_u8.numel() + gs13_d.numel() * 4 + w2_u8.numel() + s2_u8.numel() + gs2_d.numel() * 4

        mod.w13_weight = nn.Parameter(w13_u8, requires_grad=False)
        mod.w2_weight = nn.Parameter(w2_u8, requires_grad=False)
        mod.register_parameter("w13_weight_scale", nn.Parameter(s13_u8, requires_grad=False))
        mod.register_parameter("w13_weight_scale_2", nn.Parameter(gs13_d, requires_grad=False))
        mod.register_parameter("w2_weight_scale", nn.Parameter(s2_u8, requires_grad=False))
        mod.register_parameter("w2_weight_scale_2", nn.Parameter(gs2_d, requires_grad=False))
        mod.quant_method = S5000MtpNvFp4MoEMethod(mod.moe_runner_config)
        mod.runner = None
        mod._musa_gs13_list = gs_gate_cpu if False else gs13_d.detach().cpu().tolist()
        mod._musa_gs2_list = gs2_cpu
        mod.intermediate_size_per_partition = I
        mod.hidden_size = H
        ensure_nvfp4_large_m_scratch(device, E, H, I)
        del w13_bf16, w2_bf16
        n_quant += 1
        print(
            f"[S5000_QWEN4_OPT] mtp quantized {name} (E={E},H={H},I={I}): "
            f"{bf16_bytes / 1e9:.3f} GB -> {fp4_bytes / 1e9:.3f} GB NVFP4",
            flush=True,
        )

    if n_quant > 0:
        torch.musa.empty_cache()
    return n_quant


def _get_qsa_paged_lib():
    global _QSA_PAGED_LIB, _QSA_PAGED_TRIED
    if _QSA_PAGED_TRIED:
        return _QSA_PAGED_LIB
    _QSA_PAGED_TRIED = True
    for path in _so_candidates("libmp31_qsa_paged_decode.so"):
        if os.path.exists(path):
            try:
                lib = ctypes.CDLL(path)
                lib.mp31_qsa_paged_decode.argtypes = (
                    [ctypes.c_uint64] * 11
                    + [ctypes.c_int32] * 5
                    + [ctypes.c_int64] * 8
                    + [ctypes.c_float, ctypes.c_int32, ctypes.c_int32]
                )
                lib.mp31_qsa_paged_decode.restype = ctypes.c_int32
                _QSA_PAGED_LIB = lib
                return lib
            except Exception as exc:
                print(f"[S5000_QWEN4_OPT] failed loading {path}: {exc}", flush=True)
    return None


def _get_qsa_scratch(
    device: torch.device,
    bks_needed: int,
    group_size: int = 8,
    head_dim: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (device, int(group_size), int(head_dim))
    cached = _QSA_SCRATCH.get(key)
    cap_bks = max(4096, int(bks_needed))
    if cached is None or cached[0] < int(bks_needed):
        alloc_bks = cap_bks if cached is None else max(cap_bks, int(bks_needed))
        po = torch.zeros(
            (alloc_bks * group_size, head_dim),
            dtype=torch.float32,
            device=device,
        )
        pl = torch.full(
            (alloc_bks * group_size,),
            -float("inf"),
            dtype=torch.float32,
            device=device,
        )
        cached = (alloc_bks, po, pl)
        _QSA_SCRATCH[key] = cached
    return cached[1], cached[2]


@triton.jit
def _mp31_paged_qsa_split_tc_kernel(
    Q, K, V, ReqToTok, ReqIdx, TopkIdx, SeqLens,
    PartO, PartLse,
    sm_scale_log2e,
    topk, num_splits,
    sq_b, sq_h,
    sk_s, sk_h,
    sv_s, sv_h,
    sr_r, st_b,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    split_id = tl.program_id(0)
    bk = tl.program_id(1)
    b = bk // NUM_KV_HEADS
    kvh = bk % NUM_KV_HEADS

    seq_len = tl.load(SeqLens + b)
    req_idx = tl.maximum(tl.load(ReqIdx + b), 0)
    per_split = tl.cdiv(topk, num_splits)
    c_start = split_id * per_split
    c_end = tl.minimum(topk, c_start + per_split)

    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    h_mask = offs_m < GROUP_SIZE

    split_base = ((b.to(tl.int64) * NUM_KV_HEADS + kvh) * num_splits + split_id) * GROUP_SIZE
    if c_start >= c_end or seq_len <= 0:
        tl.store(PartLse + split_base + offs_m, -float("inf"), mask=h_mask)
        return

    q_ptrs = Q + b.to(tl.int64) * sq_b + (kvh * GROUP_SIZE + offs_m[:, None]) * sq_h + offs_d[None, :]
    q_tile = tl.load(q_ptrs, mask=h_mask[:, None], other=0.0)
    q_scaled = (q_tile.to(tl.float32) * sm_scale_log2e).to(tl.bfloat16)

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    offs_n = tl.arange(0, BLOCK_N)
    req_base = ReqToTok + req_idx.to(tl.int64) * sr_r
    idx_base = TopkIdx + b.to(tl.int64) * st_b
    k_head_base = K + kvh * sk_h
    v_head_base = V + kvh * sv_h

    for col0 in range(c_start, c_end, BLOCK_N):
        cols = col0 + offs_n
        in_split = cols < c_end
        pos = tl.load(idx_base + cols, mask=in_split, other=-1)
        valid = in_split & (pos >= 0) & (pos < seq_len)
        safe_pos = tl.where(valid, pos, 0)
        slots = tl.maximum(tl.load(req_base + safe_pos, mask=valid, other=0), 0).to(tl.int64)

        k_tile = tl.load(
            k_head_base + slots[None, :] * sk_s + offs_d[:, None],
            mask=valid[None, :],
            other=0.0,
        ).to(tl.bfloat16)
        scores = tl.dot(q_scaled, k_tile)
        scores = tl.where(valid[None, :], scores, -float("inf"))

        row_max = tl.max(scores, axis=1)
        next_m = tl.maximum(m_i, row_max)
        safe_next_m = tl.where(next_m == -float("inf"), 0.0, next_m)
        alpha = tl.where(m_i == -float("inf"), 0.0, tl.math.exp2(m_i - safe_next_m))
        p = tl.where(valid[None, :], tl.math.exp2(scores - safe_next_m[:, None]), 0.0)

        v_tile = tl.load(
            v_head_base + slots[:, None] * sv_s + offs_d[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        acc = tl.dot(p.to(tl.bfloat16), v_tile, acc * alpha[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = next_m

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out_split = acc * inv_l[:, None]
    lse = tl.where((l_i > 0.0) & (m_i > -float("inf")), m_i + tl.math.log2(l_i), -float("inf"))
    tl.store(PartO + (split_base + offs_m[:, None]) * HEAD_DIM + offs_d[None, :], out_split, mask=h_mask[:, None])
    tl.store(PartLse + split_base + offs_m, lse, mask=h_mask)


@triton.jit
def _mp31_paged_qsa_combine_kernel(
    PartO, PartLse, Out,
    num_kv_heads, group_size, num_splits, num_q_heads,
    HEAD_DIM: tl.constexpr, SPLITS_P2: tl.constexpr,
):
    bh = tl.program_id(0)
    b = bh // num_q_heads
    qh = bh % num_q_heads
    kvh = qh // group_size
    h = qh % group_size
    offs_s = tl.arange(0, SPLITS_P2)
    s_mask = offs_s < num_splits
    offs_d = tl.arange(0, HEAD_DIM)

    bk_base = (b.to(tl.int64) * num_kv_heads + kvh) * num_splits
    lse = tl.load(PartLse + (bk_base + offs_s) * group_size + h, mask=s_mask, other=-float("inf"))
    m_max = tl.max(lse, axis=0)
    safe_m = tl.where(m_max == -float("inf"), 0.0, m_max)
    w = tl.where(lse > -float("inf"), tl.math.exp2(lse - safe_m), 0.0)
    w_sum = tl.sum(w, axis=0)
    valid_s = s_mask & (w > 0.0)
    po = tl.load(
        PartO + (((bk_base + offs_s[:, None]) * group_size + h) * HEAD_DIM) + offs_d[None, :],
        mask=valid_s[:, None],
        other=0.0,
    )
    out = tl.sum(po * w[:, None], axis=0) / tl.where(w_sum > 0.0, w_sum, 1.0)
    tl.store(Out + bh.to(tl.int64) * HEAD_DIM + offs_d, out.to(tl.bfloat16))


def mp31_qsa_paged_sparse_decode(
    q: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    req_to_token: torch.Tensor,
    req_indices: torch.Tensor,
    topk_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    sm_scale: float,
    num_splits: int = 0,
    warps_per_cta: int = 0,
    backend: Optional[str] = None,
    block_n: int = 0,
) -> torch.Tensor:
    """Direct Paged Sparse GQA Decode on MP31 supporting BF16 / fp8_e4m3 / fp8_e5m2 KV pools."""
    q3 = q.reshape(q.shape[0], -1, 256) if q.dim() == 2 else q
    B = int(q3.shape[0])
    num_q_heads = int(q3.shape[1])
    num_kv_heads = int(k_buffer.shape[1])
    head_dim = int(q3.shape[2])
    group_size = num_q_heads // num_kv_heads
    topk = int(topk_indices.shape[1])

    if req_to_token.dtype != torch.int32 or req_to_token.stride(1) != 1:
        req_to_token = req_to_token.to(torch.int32).contiguous()
    if req_indices.dtype != torch.int32 or not req_indices.is_contiguous():
        req_indices = req_indices.to(torch.int32).contiguous()
    if topk_indices.dtype != torch.int32 or topk_indices.stride(-1) != 1:
        topk_indices = topk_indices.to(torch.int32).contiguous()
    if seq_lens.dtype != torch.int32 or not seq_lens.is_contiguous():
        seq_lens = seq_lens.to(torch.int32).contiguous()

    chosen_backend = (backend or os.environ.get("XTS_S5000_QSA_BACKEND", "triton_tc")).strip().lower()
    if (
        chosen_backend == "triton_tc"
        and group_size == 8
        and head_dim == 256
        and num_kv_heads == 2
        and k_buffer.dtype in (torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2)
        and v_buffer.dtype == k_buffer.dtype
    ):
        if q3.dtype != torch.bfloat16 or q3.stride(-1) != 1:
            q3 = q3.to(torch.bfloat16).contiguous()

        bn = int(block_n) if block_n > 0 else int(os.environ.get("XTS_S5000_QSA_BLOCK_N", "0"))
        if bn <= 0:
            bn = 64 if k_buffer.dtype == torch.bfloat16 else 32

        if num_splits <= 0:
            env_s = int(os.environ.get("XTS_S5000_QSA_SPLITS", "0"))
            if env_s > 0:
                num_splits = env_s
            elif B <= 2:
                num_splits = 32
            elif B <= 8:
                num_splits = 16
            elif B <= 16:
                num_splits = 8
            else:
                num_splits = 4
        num_splits = max(1, min(64, int(num_splits), (max(1, topk) + bn - 1) // bn))

        po, pl = _get_qsa_scratch(q3.device, B * num_kv_heads * num_splits, group_size, head_dim)
        out = torch.empty((B, num_q_heads, head_dim), dtype=q3.dtype, device=q3.device)

        # Pass k_buffer / v_buffer with their true dtype (do NOT view as uint8!) so tl.load().to(tl.bfloat16) decodes FP8.
        _mp31_paged_qsa_split_tc_kernel[(num_splits, B * num_kv_heads)](
            q3,
            k_buffer,
            v_buffer,
            req_to_token,
            req_indices,
            topk_indices,
            seq_lens,
            po,
            pl,
            float(sm_scale) * 1.4426950408889634,
            topk,
            num_splits,
            int(q3.stride(0)),
            int(q3.stride(1)),
            int(k_buffer.stride(0)),
            int(k_buffer.stride(1)),
            int(v_buffer.stride(0)),
            int(v_buffer.stride(1)),
            int(req_to_token.stride(0)),
            int(topk_indices.stride(0)),
            NUM_KV_HEADS=2,
            GROUP_SIZE=8,
            BLOCK_M=16,
            BLOCK_N=bn,
            HEAD_DIM=256,
            num_warps=4,
            num_stages=1,
        )
        _mp31_paged_qsa_combine_kernel[(B * num_q_heads,)](
            po,
            pl,
            out,
            num_kv_heads,
            group_size,
            num_splits,
            num_q_heads,
            HEAD_DIM=256,
            SPLITS_P2=triton.next_power_of_2(num_splits),
            num_warps=4,
            num_stages=1,
        )
        return out.reshape(B, num_q_heads * head_dim)

    lib = _get_qsa_paged_lib()
    if lib is None:
        raise RuntimeError("libmp31_qsa_paged_decode.so not loaded")

    if (
        q3.dtype != torch.bfloat16
        or q3.stride(-1) != 1
        or (q3.stride(0) & 7) != 0
        or (q3.stride(1) & 7) != 0
    ):
        q3 = q3.to(torch.bfloat16).contiguous()

    if k_buffer.dtype == torch.bfloat16:
        kv_mode = 0
        k_arg, v_arg = k_buffer, v_buffer
    elif k_buffer.dtype == torch.float8_e4m3fn:
        kv_mode = 1
        k_arg, v_arg = k_buffer.view(torch.uint8), v_buffer.view(torch.uint8)
    elif k_buffer.dtype == torch.float8_e5m2:
        kv_mode = 2
        k_arg, v_arg = k_buffer.view(torch.uint8), v_buffer.view(torch.uint8)
    else:
        raise ValueError(f"Unsupported QSA KV dtype on MP31: {k_buffer.dtype}")

    if warps_per_cta <= 0:
        env_w = int(os.environ.get("XTS_S5000_QSA_WARPS", "0"))
        if env_w > 0:
            warps_per_cta = env_w
        else:
            warps_per_cta = 4 if (B >= 8 or (B == 1 and kv_mode != 0)) else 2
    if num_splits <= 0:
        env_s = int(os.environ.get("XTS_S5000_QSA_SPLITS", "0"))
        if env_s > 0:
            num_splits = env_s
        elif B == 1 and kv_mode == 1:
            num_splits = 16
        elif B <= 8:
            num_splits = 32 if B <= 2 else 16
        else:
            target_ctas = int(os.environ.get("XTS_S5000_QSA_CTAS", "256"))
            num_splits = min(64, max(4, (target_ctas + B * num_kv_heads - 1) // (B * num_kv_heads)))

    po, pl = _get_qsa_scratch(q3.device, B * num_kv_heads * num_splits, group_size, head_dim)
    out = torch.empty((B, num_q_heads, head_dim), dtype=q3.dtype, device=q3.device)

    rc = int(
        lib.mp31_qsa_paged_decode(
            _stream_ptr(q3.device),
            q3.data_ptr(),
            k_arg.data_ptr(),
            v_arg.data_ptr(),
            req_to_token.data_ptr(),
            req_indices.data_ptr(),
            topk_indices.data_ptr(),
            seq_lens.data_ptr(),
            po.data_ptr(),
            pl.data_ptr(),
            out.data_ptr(),
            B,
            num_q_heads,
            num_kv_heads,
            topk,
            num_splits,
            int(q3.stride(0)),
            int(q3.stride(1)),
            int(k_arg.stride(0)),
            int(k_arg.stride(1)),
            int(v_arg.stride(0)),
            int(v_arg.stride(1)),
            int(req_to_token.stride(0)),
            int(topk_indices.stride(0)),
            float(sm_scale),
            int(warps_per_cta),
            int(kv_mode),
        )
    )
    if rc != 0:
        raise RuntimeError(f"mp31_qsa_paged_decode failed rc={rc}")
    return out.reshape(B, num_q_heads * head_dim)

