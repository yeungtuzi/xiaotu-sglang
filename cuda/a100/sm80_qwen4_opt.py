"""SM80 (NVIDIA A100) quantization & fused kernel optimizations for Qwen4-35B-A3B.

All runtime hooks in SGLang are gated on XTS_QWEN4_SM80_OPT=1 (default off),
ensuring zero behavioral impact on non-Qwen4 services (e.g. DS41F on :8700).
"""
from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import logging
import os
import re
import sysconfig
from typing import Any, Dict, Optional, Tuple

import torch
from torch import nn

from sglang.srt.layers.quantization.base_config import QuantizeMethodBase
from sglang.srt.layers.quantization.marlin_utils import (
    marlin_make_workspace,
    marlin_permute_scales,
    should_use_atomic_add_reduce,
    unified_apply_gptq_marlin_gemm_with_wtype,
)
from sglang.srt.layers.quantization.marlin_utils_fp4 import (
    apply_fp4_marlin_linear,
    nvfp4_marlin_process_global_scale,
    nvfp4_marlin_process_scales,
    prepare_moe_nvfp4_layer_for_marlin,
)
from sglang.srt.layers.quantization.marlin_utils_fp8 import (
    apply_fp8_marlin_linear,
    fp8_fused_exponent_bias_into_scales,
    pack_fp8_to_int32,
)
from sglang.srt.layers.quantization.utils import get_scalar_types
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    get_tc_piecewise_forward_context,
)

logger = logging.getLogger(__name__)

_EXT_MOD = None
_MARLIN_WORKSPACES: Dict[torch.device, torch.Tensor] = {}
_HC_TRAW_SCRATCH: Dict[Tuple[torch.device, int, int], torch.Tensor] = {}
_QSA_PARTIAL_SCRATCH: Dict[
    Tuple[torch.device, int, int, int, int, int], Tuple[torch.Tensor, torch.Tensor]
] = {}

_FP8_E4M3_MAX = 448.0
_DECODER_QKV_RE = re.compile(r"(?:^|\.)layers\.\d+\.(?:self_attn\.)?qkv_proj$")
_DECODER_O_RE = re.compile(r"(?:^|\.)layers\.\d+\.(?:self_attn\.)?o_proj$")


def is_qwen4_sm80_opt_enabled() -> bool:
    return os.environ.get("XTS_QWEN4_SM80_OPT", "0") == "1"


def _get_marlin_workspace(device: torch.device) -> torch.Tensor:
    ws = _MARLIN_WORKSPACES.get(device)
    if ws is None or ws.device != device:
        ws = marlin_make_workspace(device, max_blocks_per_sm=4)
        _MARLIN_WORKSPACES[device] = ws
    return ws


# ---------------------------------------------------------------------------
# Custom SM80 CUDA Extension Loader (sm80_qwen4_kernels.cu)
# ---------------------------------------------------------------------------


def _build_dir() -> str:
    return os.environ.get(
        "XTS_SM80_QWEN4_BUILD_DIR",
        os.path.expanduser("~/lvllm/xiaotu-sglang/sm80_qwen4_ext"),
    )


def _source_path() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    cand = os.path.join(here, "sm80_qwen4_kernels.cu")
    if os.path.isfile(cand):
        return cand
    alt = os.path.expanduser("~/lvllm/xiaotu-sglang/a100/sm80_qwen4_kernels.cu")
    if os.path.isfile(alt):
        return alt
    raise FileNotFoundError(f"Cannot locate sm80_qwen4_kernels.cu (tried {cand}, {alt})")


def _find_nvcc() -> str:
    cuda_home = os.environ.get(
        "CUDA_HOME", os.path.expanduser("~/lvllm/xiaotu-sglang/cuda_home")
    )
    cand = os.path.join(cuda_home, "bin", "nvcc")
    if os.path.isfile(cand):
        return cand
    return "nvcc"


def load_sm80_qwen4_ext():
    """Compile (if needed) and load the SM80 Qwen4 CUDA extension."""
    global _EXT_MOD
    if _EXT_MOD is not None:
        return _EXT_MOD

    import subprocess
    from torch.utils.cpp_extension import include_paths, library_paths

    src = _source_path()
    with open(src, "rb") as f:
        src_hash = hashlib.sha256(f.read()).hexdigest()[:12]

    out_dir = _build_dir()
    os.makedirs(out_dir, exist_ok=True)
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    mod_name = f"sm80_qwen4_kernels_{src_hash}"
    so_path = os.path.join(out_dir, f"{mod_name}{ext_suffix}")
    lock_path = os.path.join(out_dir, f".build_{src_hash}.lock")

    with open(lock_path, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            if not os.path.isfile(so_path):
                nvcc = _find_nvcc()
                py_inc = sysconfig.get_paths()["include"]
                torch_incs = include_paths(device_type="cuda")
                torch_libs = library_paths(device_type="cuda")
                cuda_home = os.environ.get(
                    "CUDA_HOME", os.path.expanduser("~/lvllm/xiaotu-sglang/cuda_home")
                )
                cuda_lib = os.path.join(cuda_home, "lib64")
                tmp_so = f"{so_path}.tmp.{os.getpid()}"

                cmd = [
                    nvcc,
                    "-std=c++17",
                    "-O3",
                    "--shared",
                    "-Xcompiler",
                    "-fPIC",
                    "-gencode=arch=compute_80,code=sm_80",
                    "-gencode=arch=compute_80,code=compute_80",
                    "--use_fast_math",
                    f"-DTORCH_EXTENSION_NAME={mod_name}",
                    "-DTORCH_API_INCLUDE_EXTENSION_H",
                ]
                if os.path.exists("/usr/bin/g++-11"):
                    cmd.append("-ccbin=/usr/bin/g++-11")
                cmd.extend(["-I", py_inc])
                for inc in torch_incs:
                    cmd.extend(["-I", inc])
                nvidia_cu_inc = os.path.join(
                    os.path.dirname(os.path.dirname(torch.__file__)),
                    "nvidia",
                    "cu13",
                    "include",
                )
                if os.path.isdir(nvidia_cu_inc):
                    cmd.extend(["-I", nvidia_cu_inc])
                for ld in torch_libs + ([cuda_lib] if os.path.isdir(cuda_lib) else []):
                    cmd.extend(["-L", ld, "-Xlinker", f"-rpath,{ld}"])
                cmd.extend(
                    [
                        src,
                        "-o",
                        tmp_so,
                        "-lc10",
                        "-lc10_cuda",
                        "-ltorch",
                        "-ltorch_cpu",
                        "-ltorch_cuda",
                        "-ltorch_python",
                    ]
                )
                res = subprocess.run(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
                )
                if res.returncode != 0:
                    raise RuntimeError(
                        f"nvcc compile failed (rc={res.returncode}):\n"
                        f"CMD: {' '.join(cmd)}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
                    )
                os.replace(tmp_so, so_path)
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)

    spec = importlib.util.spec_from_file_location(mod_name, so_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load spec for {so_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _EXT_MOD = mod
    return _EXT_MOD


# ---------------------------------------------------------------------------
# 1. SM80 W8A16 FP8-Marlin Hybrid Linear (Dense & Target LM Head)
# ---------------------------------------------------------------------------


class Sm80Fp8MarlinHybridLinearMethod(QuantizeMethodBase):
    """W8A16 E4M3FN Marlin Tensor Core linear method for SM80."""

    def __init__(self, use_fp32_reduce: bool = True) -> None:
        self.use_fp32_reduce = use_fp32_reduce

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        n = layer.output_size_per_partition
        k = layer.input_size_per_partition
        orig_shape = x.shape
        x_2d = x.reshape(-1, k)
        if x_2d.shape[0] == 0:
            return torch.empty((*orig_shape[:-1], n), dtype=x.dtype, device=x.device)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        ws = _get_marlin_workspace(x.device)
        out = apply_fp8_marlin_linear(
            input=x_2d,
            weight=layer.weight,
            weight_scale=layer.weight_scale,
            workspace=ws,
            size_n=n,
            size_k=k,
            bias=bias,
            use_fp32_reduce=self.use_fp32_reduce,
        )
        return out.reshape(*orig_shape[:-1], n)


@torch.no_grad()
def quantize_linear_to_sm80_fp8_marlin(
    linear: nn.Module,
    group_size: int = 128,
    chunk_rows: int = 16384,
) -> bool:
    """Quantize a BF16/FP16 linear module in-place to SM80 W8A16 FP8 Marlin."""
    from sglang.kernels.ops.quantization.gptq_marlin_repack import gptq_marlin_repack

    weight = getattr(linear, "weight", None)
    if weight is None or not weight.is_cuda or weight.ndim != 2:
        return False
    if weight.dtype not in (torch.bfloat16, torch.float16):
        return False

    orig_dtype = weight.dtype
    n, k = int(weight.shape[0]), int(weight.shape[1])
    if n % 64 != 0 or k % 128 != 0:
        logger.warning(
            "SM80 FP8 Marlin skipped: shape (%d, %d) incompatible with Marlin (N%%64, K%%128)",
            n,
            k,
        )
        return False
    if group_size not in (-1, 32, 128) or (group_size > 0 and k % group_size != 0):
        group_size = -1

    num_groups = 1 if group_size == -1 else (k // group_size)
    q_u8 = torch.empty((n, k), dtype=torch.float8_e4m3fn, device=weight.device)
    scales_k_n = torch.empty((num_groups, n), dtype=orig_dtype, device=weight.device)

    for n0 in range(0, n, chunk_rows):
        n1 = min(n0 + chunk_rows, n)
        wf = weight[n0:n1].detach().float()
        if group_size == -1:
            amax = wf.abs().amax(dim=1).clamp_min(1e-12)
            sc = amax / _FP8_E4M3_MAX
            q_chunk = (wf / sc.unsqueeze(1)).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(
                torch.float8_e4m3fn
            )
            scales_k_n[0, n0:n1] = sc.to(orig_dtype)
        else:
            wg = wf.view(n1 - n0, num_groups, group_size)
            amax = wg.abs().amax(dim=2).clamp_min(1e-12)
            sc = amax / _FP8_E4M3_MAX  # [chunk, num_groups]
            q_chunk = (wg / sc.unsqueeze(2)).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).reshape(
                n1 - n0, k
            ).to(torch.float8_e4m3fn)
            scales_k_n[:, n0:n1] = sc.T.to(orig_dtype)
        q_u8[n0:n1] = q_chunk
        del wf, q_chunk

    q_i32 = pack_fp8_to_int32(q_u8, size_k_first=False).T.contiguous()  # [K//4, N]
    del q_u8
    perm = torch.empty(0, dtype=torch.int, device=weight.device)
    marlin_qweight = gptq_marlin_repack(
        b_q_weight=q_i32,
        perm=perm,
        size_k=k,
        size_n=n,
        num_bits=8,
    )
    del q_i32

    marlin_scales = marlin_permute_scales(
        s=scales_k_n, size_k=k, size_n=n, group_size=group_size
    )
    marlin_scales = fp8_fused_exponent_bias_into_scales(marlin_scales).contiguous()
    del scales_k_n

    linear.weight = nn.Parameter(marlin_qweight, requires_grad=False)
    linear.register_parameter(
        "weight_scale", nn.Parameter(marlin_scales, requires_grad=False)
    )
    linear.orig_dtype = orig_dtype
    linear.output_size_per_partition = n
    linear.input_size_per_partition = k
    linear.quant_method = Sm80Fp8MarlinHybridLinearMethod(
        use_fp32_reduce=os.environ.get("XTS_SM80_FP32_REDUCE", "1") == "1"
    )
    del weight
    return True


# ---------------------------------------------------------------------------
# 2. Pure-CUDA/PyTorch 4-bit Quantizers (NVFP4 & uint4b8) for Draft Head + MTP MoE
# ---------------------------------------------------------------------------

_NVFP4_THRESHOLDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


@torch.no_grad()
def quantize_2d_to_nvfp4(
    weight: torch.Tensor,
    chunk_rows: int = 8192,
    global_scale: Optional[torch.Tensor] = None,
    target_device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize BF16/FP16 [N, K] tensor to serialized NVFP4 (uint8 [N, K//2], e4m3 [N, K//16], scale2)."""
    n, k = int(weight.shape[0]), int(weight.shape[1])
    assert k % 16 == 0, f"K={k} must be divisible by 16"
    dev = target_device if target_device is not None else weight.device

    if global_scale is None:
        amax_all = torch.tensor(0.0, device=dev, dtype=torch.float32)
        for n0 in range(0, n, chunk_rows):
            n1 = min(n0 + chunk_rows, n)
            wc = weight[n0:n1].to(device=dev, non_blocking=False)
            amax_all = torch.maximum(amax_all, wc.abs().max().float())
        gs_f32 = (amax_all / (_FP8_E4M3_MAX * 6.0)).clamp_min(1e-12)
    else:
        gs_f32 = global_scale.to(device=dev, dtype=torch.float32).clamp_min(1e-12)

    q_u8 = torch.empty((n, k // 2), dtype=torch.uint8, device=dev)
    sf_e4m3 = torch.empty((n, k // 16), dtype=torch.float8_e4m3fn, device=dev)

    for n0 in range(0, n, chunk_rows):
        n1 = min(n0 + chunk_rows, n)
        wc = weight[n0:n1].to(device=dev, non_blocking=False)
        wg = wc.detach().float().view(n1 - n0, k // 16, 16)
        bmax = wg.abs().amax(dim=2, keepdim=True)
        raw_sf = (bmax / (6.0 * gs_f32)).clamp(max=_FP8_E4M3_MAX)
        # Keep non-zero blocks strictly representable in positive e4m3
        sf_chunk = raw_sf.to(torch.float8_e4m3fn)
        eff_sc = (sf_chunk.float() * gs_f32).clamp_min(1e-12)

        v = wg / eff_sc
        neg = (v < 0).to(torch.uint8) << 3
        av = v.abs()
        code = torch.zeros_like(neg)
        for thr in _NVFP4_THRESHOLDS:
            code += (av >= thr).to(torch.uint8)
        nibble = neg | code  # [chunk, K//16, 16]
        pairs = nibble.view(n1 - n0, k // 2, 2)
        q_u8[n0:n1] = pairs[..., 0] | (pairs[..., 1] << 4)
        sf_e4m3[n0:n1] = sf_chunk.squeeze(2)

    return q_u8, sf_e4m3, gs_f32.to(weight.dtype)


@torch.no_grad()
def _pack_u4_to_i32_k(q_u8_n_k: torch.Tensor) -> torch.Tensor:
    """Pack [N, K] 4-bit codes (0..15) along K into [K // 8, N] int32 for gptq_marlin_repack."""
    n, k = q_u8_n_k.shape
    assert k % 8 == 0
    q8 = q_u8_n_k.view(n, k // 8, 8).to(torch.int64)
    packed = torch.zeros((n, k // 8), dtype=torch.int64, device=q_u8_n_k.device)
    for idx in range(8):
        packed |= (q8[..., idx] & 0xF) << (idx * 4)
    return packed.to(torch.int32).T.contiguous()  # [K // 8, N]


@torch.no_grad()
def quantize_2d_to_uint4b8(
    weight: torch.Tensor,
    group_size: int = 128,
    chunk_rows: int = 16384,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric 4-bit uint4b8 quantizer producing Marlin-repackable ([K//8, N] i32, [K//gs, N] scale)."""
    orig_dtype = weight.dtype
    n, k = int(weight.shape[0]), int(weight.shape[1])
    assert k % group_size == 0
    num_groups = k // group_size
    dev = weight.device

    q_i32 = torch.empty((k // 8, n), dtype=torch.int32, device=dev)
    scales_k_n = torch.empty((num_groups, n), dtype=orig_dtype, device=dev)

    for n0 in range(0, n, chunk_rows):
        n1 = min(n0 + chunk_rows, n)
        wg = weight[n0:n1].detach().float().view(n1 - n0, num_groups, group_size)
        amax = wg.abs().amax(dim=2).clamp_min(1e-12)
        sc = amax / 7.0
        q = torch.clamp(torch.round(wg / sc.unsqueeze(2)) + 8.0, 0.0, 15.0).to(
            torch.uint8
        ).view(n1 - n0, k)
        q_i32[:, n0:n1] = _pack_u4_to_i32_k(q)
        scales_k_n[:, n0:n1] = sc.T.to(orig_dtype)
    return q_i32, scales_k_n


class Sm80NvFp4MarlinLinearMethod(QuantizeMethodBase):
    """W4A16 NVFP4 Marlin linear method for SM80 private draft LM head."""

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        n = layer.output_size_per_partition
        k = layer.input_size_per_partition
        orig_shape = x.shape
        x_2d = x.reshape(-1, k)
        if x_2d.shape[0] == 0:
            return torch.empty((*orig_shape[:-1], n), dtype=x.dtype, device=x.device)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        ws = _get_marlin_workspace(x.device)
        out = apply_fp4_marlin_linear(
            input=x_2d,
            weight=layer.weight,
            weight_scale=layer.weight_scale,
            weight_global_scale=layer.weight_global_scale,
            workspace=ws,
            size_n=n,
            size_k=k,
            bias=bias,
            use_fp32_reduce=True,
        )
        return out.reshape(*orig_shape[:-1], n)


class Sm80Uint4B8MarlinLinearMethod(QuantizeMethodBase):
    """W4A16 symmetric uint4b8 Marlin linear method for SM80 private draft LM head."""

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        ScalarType, scalar_types = get_scalar_types()
        n = layer.output_size_per_partition
        k = layer.input_size_per_partition
        orig_shape = x.shape
        x_2d = x.reshape(-1, k)
        if x_2d.shape[0] == 0:
            return torch.empty((*orig_shape[:-1], n), dtype=x.dtype, device=x.device)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()

        use_atomic_add = should_use_atomic_add_reduce(
            m=x_2d.shape[0], n=n, k=k, device=x.device, dtype=x.dtype
        )
        ws = _get_marlin_workspace(x.device)
        empty = layer._empty_i32
        out = unified_apply_gptq_marlin_gemm_with_wtype(
            input=x_2d,
            weight=layer.weight,
            weight_scale=layer.weight_scale,
            weight_zp=empty,
            g_idx=empty,
            g_idx_sort_indices=empty,
            workspace=ws,
            wtype_id=scalar_types.uint4b8.id,
            output_size_per_partition=n,
            input_size_per_partition=k,
            is_k_full=True,
            use_atomic_add=use_atomic_add,
            use_fp32_reduce=True,
            is_zp_float=False,
        )
        if bias is not None:
            out.add_(bias)
        return out.reshape(*orig_shape[:-1], n)


@torch.no_grad()
def install_sm80_w4_draft_lm_head(
    lm_head: nn.Module,
    raw_weight: torch.Tensor,
    mode: str = "nvfp4",
    group_size: int = 128,
) -> bool:
    """Install quantized 4-bit Marlin weights onto draft lm_head without affecting target head."""
    from sglang.kernels.ops.quantization.gptq_marlin_repack import gptq_marlin_repack

    orig_dtype = raw_weight.dtype
    if orig_dtype not in (torch.bfloat16, torch.float16):
        raw_weight = raw_weight.to(torch.bfloat16)
        orig_dtype = torch.bfloat16

    n, k = int(raw_weight.shape[0]), int(raw_weight.shape[1])
    dev = lm_head.weight.device
    perm = torch.empty(0, dtype=torch.int, device=dev)

    if mode == "nvfp4":
        q_u8, sf_e4m3, gs = quantize_2d_to_nvfp4(
            raw_weight, chunk_rows=16384, target_device=dev
        )
        q_i32 = q_u8.view(torch.int32).T.contiguous()
        del q_u8
        marlin_qweight = gptq_marlin_repack(
            b_q_weight=q_i32, perm=perm, size_k=k, size_n=n, num_bits=4
        )
        del q_i32
        marlin_scales = marlin_permute_scales(
            s=sf_e4m3.T.contiguous().to(orig_dtype),
            size_k=k,
            size_n=n,
            group_size=16,
        )
        marlin_scales = nvfp4_marlin_process_scales(marlin_scales).contiguous()
        global_scale = nvfp4_marlin_process_global_scale(gs.to(orig_dtype)).contiguous()
        old_w = lm_head.weight
        lm_head.weight = nn.Parameter(marlin_qweight, requires_grad=False)
        del old_w
        lm_head.register_parameter(
            "weight_scale", nn.Parameter(marlin_scales, requires_grad=False)
        )
        lm_head.register_parameter(
            "weight_global_scale", nn.Parameter(global_scale, requires_grad=False)
        )
        lm_head.quant_method = Sm80NvFp4MarlinLinearMethod()
    else:
        raw_cuda = raw_weight.to(device=dev, copy=False)
        q_i32, scales_k_n = quantize_2d_to_uint4b8(
            raw_cuda, group_size=group_size, chunk_rows=16384
        )
        del raw_cuda
        marlin_qweight = gptq_marlin_repack(
            b_q_weight=q_i32, perm=perm, size_k=k, size_n=n, num_bits=4
        )
        del q_i32
        marlin_scales = marlin_permute_scales(
            s=scales_k_n, size_k=k, size_n=n, group_size=group_size
        ).contiguous()
        del scales_k_n
        old_w = lm_head.weight
        lm_head.weight = nn.Parameter(marlin_qweight, requires_grad=False)
        del old_w
        lm_head.register_parameter(
            "weight_scale", nn.Parameter(marlin_scales, requires_grad=False)
        )
        lm_head._empty_i32 = torch.empty(0, dtype=torch.int32, device=dev)
        lm_head.quant_method = Sm80Uint4B8MarlinLinearMethod()

    lm_head.orig_dtype = orig_dtype
    lm_head.output_size_per_partition = n
    lm_head.input_size_per_partition = k
    return True


@torch.no_grad()
def quantize_mtp_experts_sm80_w4_marlin(
    moe_layer: nn.Module,
    mode: str = "nvfp4",
    group_size: int = 128,
) -> bool:
    """Quantize BF16 MTP FusedMoE layer in-place to 4-bit Marlin W4A16 (NVFP4 or uint4b8)."""
    from sglang.kernels.ops.quantization.gptq_marlin_repack import gptq_marlin_repack
    from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import fused_marlin_moe

    w13 = getattr(moe_layer, "w13_weight", None)
    w2 = getattr(moe_layer, "w2_weight", None)
    if w13 is None or w2 is None or w13.dtype not in (torch.bfloat16, torch.float16):
        return False

    dev = w13.device
    param_dtype = w13.dtype
    num_experts, w13_n, w13_k = int(w13.shape[0]), int(w13.shape[1]), int(w13.shape[2])
    w2_n, w2_k = int(w2.shape[1]), int(w2.shape[2])
    perm = torch.empty(0, dtype=torch.int, device=dev)

    if mode == "nvfp4":
        # Shared global scale across experts matches ModelOpt per-expert tensors (vector [E]).
        w13_q_list, w13_s_list, w13_g2_list = [], [], []
        w2_q_list, w2_s_list, w2_g2_list = [], [], []
        for e in range(num_experts):
            q13, sf13, g13 = quantize_2d_to_nvfp4(w13.data[e], chunk_rows=w13_n)
            m_q13 = gptq_marlin_repack(
                b_q_weight=q13.view(torch.int32).T.contiguous(),
                perm=perm,
                size_k=w13_k,
                size_n=w13_n,
                num_bits=4,
            )
            m_s13 = nvfp4_marlin_process_scales(
                marlin_permute_scales(
                    sf13.T.contiguous().to(param_dtype),
                    size_k=w13_k,
                    size_n=w13_n,
                    group_size=16,
                )
            )
            w13_q_list.append(m_q13)
            w13_s_list.append(m_s13)
            w13_g2_list.append(nvfp4_marlin_process_global_scale(g13.to(param_dtype)))

            q2, sf2, g2 = quantize_2d_to_nvfp4(w2.data[e], chunk_rows=w2_n)
            m_q2 = gptq_marlin_repack(
                b_q_weight=q2.view(torch.int32).T.contiguous(),
                perm=perm,
                size_k=w2_k,
                size_n=w2_n,
                num_bits=4,
            )
            m_s2 = nvfp4_marlin_process_scales(
                marlin_permute_scales(
                    sf2.T.contiguous().to(param_dtype),
                    size_k=w2_k,
                    size_n=w2_n,
                    group_size=16,
                )
            )
            w2_q_list.append(m_q2)
            w2_s_list.append(m_s2)
            w2_g2_list.append(nvfp4_marlin_process_global_scale(g2.to(param_dtype)))

        moe_layer._xts_sm80_w13_q = torch.stack(w13_q_list).contiguous()
        moe_layer._xts_sm80_w13_s = torch.stack(w13_s_list).contiguous()
        moe_layer._xts_sm80_w13_g2 = torch.stack(w13_g2_list).reshape(-1).contiguous()
        moe_layer._xts_sm80_w2_q = torch.stack(w2_q_list).contiguous()
        moe_layer._xts_sm80_w2_s = torch.stack(w2_s_list).contiguous()
        moe_layer._xts_sm80_w2_g2 = torch.stack(w2_g2_list).reshape(-1).contiguous()
    else:
        w13_q_list, w13_s_list = [], []
        w2_q_list, w2_s_list = [], []
        for e in range(num_experts):
            q13, s13 = quantize_2d_to_uint4b8(
                w13.data[e], group_size=group_size, chunk_rows=w13_n
            )
            w13_q_list.append(
                gptq_marlin_repack(
                    b_q_weight=q13, perm=perm, size_k=w13_k, size_n=w13_n, num_bits=4
                )
            )
            w13_s_list.append(
                marlin_permute_scales(s13, size_k=w13_k, size_n=w13_n, group_size=group_size)
            )
            q2, s2 = quantize_2d_to_uint4b8(
                w2.data[e], group_size=group_size, chunk_rows=w2_n
            )
            w2_q_list.append(
                gptq_marlin_repack(
                    b_q_weight=q2, perm=perm, size_k=w2_k, size_n=w2_n, num_bits=4
                )
            )
            w2_s_list.append(
                marlin_permute_scales(s2, size_k=w2_k, size_n=w2_n, group_size=group_size)
            )
        moe_layer._xts_sm80_w13_q = torch.stack(w13_q_list).contiguous()
        moe_layer._xts_sm80_w13_s = torch.stack(w13_s_list).contiguous()
        moe_layer._xts_sm80_w13_g2 = None
        moe_layer._xts_sm80_w2_q = torch.stack(w2_q_list).contiguous()
        moe_layer._xts_sm80_w2_s = torch.stack(w2_s_list).contiguous()
        moe_layer._xts_sm80_w2_g2 = None

    moe_layer._xts_sm80_ws = _get_marlin_workspace(dev)
    moe_layer._xts_sm80_mtp_marlin = True

    # Release 1.50 GiB BF16 weights cleanly; retain minimal stub so attributes remain valid if queried.
    moe_layer.w13_weight = nn.Parameter(
        torch.empty(0, dtype=w13.dtype, device=dev), requires_grad=False
    )
    moe_layer.w2_weight = nn.Parameter(
        torch.empty(0, dtype=w2.dtype, device=dev), requires_grad=False
    )
    del w13, w2
    torch.cuda.empty_cache()
    return True


def forward_sm80_mtp_marlin_moe(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    topk_output: Any,
) -> torch.Tensor:
    """Execute 4-bit Marlin MoE for quantized MTP FusedMoE layer."""
    from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import fused_marlin_moe
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    if not hasattr(topk_output, "topk_weights"):
        from sglang.srt.layers.moe.moe_runner.marlin import _fused_unpack_packed_topk

        topk_ids, topk_weights = _fused_unpack_packed_topk(topk_output.packed_topk_ids)
        router_logits = topk_output.router_logits
    else:
        topk_ids = topk_output.topk_ids
        topk_weights = topk_output.topk_weights
        router_logits = topk_output.router_logits

    x = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
    if x.shape[0] == 0:
        return hidden_states

    return fused_marlin_moe(
        hidden_states=x,
        w1=layer._xts_sm80_w13_q,
        w2=layer._xts_sm80_w2_q,
        w1_scale=layer._xts_sm80_w13_s,
        w2_scale=layer._xts_sm80_w2_s,
        gating_output=router_logits,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        global_num_experts=layer.num_experts,
        w1_global_scale=layer._xts_sm80_w13_g2,
        w2_global_scale=layer._xts_sm80_w2_g2,
        workspace=layer._xts_sm80_ws,
        num_bits=4,
        is_k_full=True,
        inplace=False,
        routed_scaling_factor=getattr(layer, "routed_scaling_factor", None),
        activation=getattr(layer, "activation", "silu"),
        is_gated=True,
    )


# ---------------------------------------------------------------------------
# 3. Barrier-Free SM80 HyperConnection Mix (P2.1)
# ---------------------------------------------------------------------------


def _get_hc_traw_scratch(device: torch.device, rows: int, lowrank: int) -> torch.Tensor:
    key = (device, rows, lowrank)
    buf = _HC_TRAW_SCRATCH.get(key)
    if buf is None:
        buf = torch.empty((rows, lowrank), dtype=torch.float32, device=device)
        _HC_TRAW_SCRATCH[key] = buf
    return buf


@torch.no_grad()
def quantize_gated_residual_fp8_sm80(hc_mod: nn.Module) -> bool:
    """Pre-pack GatedResidual w_down/w_up into E4M3FN bytes + per-row FP32 scales."""
    w_down = getattr(hc_mod, "input_mix_weight_down", None)
    w_up = getattr(hc_mod, "input_mix_weight_up", None)
    if w_down is None or w_up is None:
        return False
    wd = w_down.weight.detach()
    wu = w_up.weight.detach()
    if wd.dtype not in (torch.bfloat16, torch.float16):
        return False

    dev = wd.device
    wd_f = wd.float()
    wd_sc = (wd_f.abs().amax(dim=1).clamp_min(1e-12) / _FP8_E4M3_MAX).contiguous()
    wd_u8 = (
        (wd_f / wd_sc.unsqueeze(1))
        .clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
        .contiguous()
    )

    wu_f = wu.float()
    wu_sc = (wu_f.abs().amax(dim=1).clamp_min(1e-12) / _FP8_E4M3_MAX).contiguous()
    wu_u8 = (
        (wu_f / wu_sc.unsqueeze(1))
        .clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
        .contiguous()
    )

    hc_mod.register_buffer("_xts_sm80_w_down_u8", wd_u8, persistent=False)
    hc_mod.register_buffer("_xts_sm80_w_down_sc", wd_sc, persistent=False)
    hc_mod.register_buffer("_xts_sm80_w_up_u8", wu_u8, persistent=False)
    hc_mod.register_buffer("_xts_sm80_w_up_sc", wu_sc, persistent=False)
    # Keep BF16 fallback weights? No — prefill M > 32 can dequant or keep BF16 if small,
    # wait: w_down+w_up is only 8 MB/block (0.68 GB total across 81 blocks).
    # For M > 32 prefill (only a few times per prompt), keep or reconstruct?
    # Releasing BF16 saves 0.68 GB; fast BF16 reconstruction for M>32 uses E4M3 * sc!
    hc_mod._xts_sm80_hc_fp8 = True
    return True


def sm80_hc_mix_supported(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
) -> bool:
    return (
        hyper_input_normed.is_cuda
        and hyper_input_normed.dtype == torch.bfloat16
        and hyper_input_normed.ndim == 2
        and 0 < hyper_input_normed.shape[0] <= 32
        and hyper_input_normed.shape[1] == hc * hs
        and w_down.shape[0] <= 256
        and (w_down.shape[0] % 32 == 0)
        and (hs % 16 == 0)
        and (hyper_input_normed.shape[1] % 8 == 0)
        and w_down.is_contiguous()
        and w_up.is_contiguous()
    )


def sm80_hc_mix_forward(
    hc_mod: Optional[nn.Module],
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
) -> torch.Tensor:
    ext = load_sm80_qwen4_ext()
    x_norm = (
        hyper_input_normed
        if hyper_input_normed.is_contiguous()
        else hyper_input_normed.contiguous()
    )
    rows = int(x_norm.shape[0])
    lowrank = int(w_down.shape[0])
    t_raw = _get_hc_traw_scratch(x_norm.device, rows, lowrank)
    out = torch.empty((rows, hs), dtype=x_norm.dtype, device=x_norm.device)
    if hc_mod is not None and getattr(hc_mod, "_xts_sm80_hc_fp8", False):
        ext.sm80_hc_mix_fp8(
            x_norm,
            hc_mod._xts_sm80_w_down_u8,
            hc_mod._xts_sm80_w_down_sc,
            hc_mod._xts_sm80_w_up_u8,
            hc_mod._xts_sm80_w_up_sc,
            t_raw,
            out,
            hc,
            hs,
        )
    else:
        ext.sm80_hc_mix_bf16(x_norm, w_down, w_up, t_raw, out, hc, hs)
    return out


# ---------------------------------------------------------------------------
# 4. Direct Paged Sparse GQA Decode/Verify for SM80 QSA (P2.2)
# ---------------------------------------------------------------------------


def _get_qsa_scratch(
    device: torch.device,
    batch: int,
    num_kv_heads: int,
    num_splits: int,
    group_size: int,
    head_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (device, batch, num_kv_heads, num_splits, group_size, head_dim)
    pair = _QSA_PARTIAL_SCRATCH.get(key)
    if pair is None:
        po = torch.empty(
            (batch, num_kv_heads, num_splits, group_size, head_dim),
            dtype=torch.float32,
            device=device,
        )
        pl = torch.empty(
            (batch, num_kv_heads, num_splits, group_size),
            dtype=torch.float32,
            device=device,
        )
        pair = (po, pl)
        _QSA_PARTIAL_SCRATCH[key] = pair
    return pair


def sm80_qsa_paged_sparse_decode(
    q: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    req_to_token: torch.Tensor,
    req_indices: torch.Tensor,
    topk_indices: torch.Tensor,
    sequence_lengths: torch.Tensor,
    sm_scale: float,
    num_splits: Optional[int] = None,
    warps_per_cta: Optional[int] = None,
    direct_slots: bool = False,
) -> torch.Tensor:
    """Direct SM80 split-KV sparse GQA over paged k_buffer/v_buffer (zero scratch KV copy)."""
    ext = load_sm80_qwen4_ext()
    if not q.is_contiguous() or (q.data_ptr() & 15) != 0:
        q = q.contiguous()
    if req_indices.dtype != torch.int32:
        req_indices = req_indices.to(torch.int32)
    if not req_indices.is_contiguous():
        req_indices = req_indices.contiguous()
    if sequence_lengths.dtype != torch.int32:
        sequence_lengths = sequence_lengths.to(torch.int32)
    if topk_indices.dtype != torch.int32 or not topk_indices.is_contiguous():
        topk_indices = topk_indices.to(torch.int32).contiguous()

    batch, num_q_heads, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    num_kv_heads = int(k_buffer.shape[1])
    group_size = num_q_heads // num_kv_heads

    if warps_per_cta is None:
        warps_per_cta = int(os.environ.get("XTS_SM80_QSA_WARPS", "2"))

    if num_splits is None:
        # Target ~108 CTAs (>= 108 SM80 SMs) for high decode occupancy with minimal combine overhead.
        target_ctas = int(os.environ.get("XTS_SM80_QSA_TARGET_CTAS", "64"))
        num_splits = min(
            64, max(1, (target_ctas + batch * num_kv_heads - 1) // (batch * num_kv_heads))
        )

    if k_buffer.dtype == torch.bfloat16:
        kv_mode = 0
        k_arg, v_arg = k_buffer, v_buffer
    elif k_buffer.dtype in (torch.float8_e4m3fn, torch.uint8):
        kv_mode = 1
        k_arg, v_arg = k_buffer.view(torch.uint8), v_buffer.view(torch.uint8)
    elif k_buffer.dtype == torch.float8_e5m2:
        kv_mode = 2
        k_arg, v_arg = k_buffer.view(torch.uint8), v_buffer.view(torch.uint8)
    else:
        raise ValueError(f"Unsupported QSA KV dtype on SM80: {k_buffer.dtype}")

    po, pl = _get_qsa_scratch(
        q.device, batch, num_kv_heads, num_splits, group_size, head_dim
    )
    out = torch.empty((batch, num_q_heads, head_dim), dtype=q.dtype, device=q.device)
    ext.sm80_qsa_paged_decode(
        q,
        k_arg,
        v_arg,
        req_to_token,
        req_indices,
        topk_indices,
        sequence_lengths,
        po,
        pl,
        out,
        float(sm_scale),
        int(num_splits),
        int(warps_per_cta),
        int(kv_mode),
        bool(direct_slots),
    )
    return out.reshape(batch, num_q_heads * head_dim)


# ---------------------------------------------------------------------------
# 5. Model Load-Time Quantization Hooks
# ---------------------------------------------------------------------------


@torch.no_grad()
def quantize_qwen4_target_sm80(model: nn.Module) -> Dict[str, int]:
    """Quantize empirically-winning BF16 target projections & lm_head on SM80."""
    stats = {"dense_fp8": 0, "lm_head_fp8": 0, "hc_fp8": 0}
    dense_gs = int(os.environ.get("XTS_SM80_DENSE_GROUPSIZE", "-1"))
    lm_head_gs = int(os.environ.get("XTS_SM80_LM_HEAD_GROUPSIZE", "128"))
    quant_out_proj = os.environ.get("XTS_SM80_QUANT_OUT_PROJ", "0") == "1"
    quant_o_proj = os.environ.get("XTS_SM80_QUANT_O_PROJ", "0") == "1"
    quant_shared = os.environ.get("XTS_SM80_QUANT_SHARED_EXPERT", "0") == "1"
    quant_hc = os.environ.get("XTS_SM80_HC_FP8", "0") == "1"

    for name, mod in model.named_modules():
        if name.startswith("visual.") or ".visual." in name:
            continue
        is_target = (
            name.endswith(".linear_attn.in_proj_qkvz")
            or _DECODER_QKV_RE.search(name) is not None
            or (quant_out_proj and name.endswith(".linear_attn.out_proj"))
            or (quant_o_proj and _DECODER_O_RE.search(name) is not None)
        )
        if is_target:
            if quantize_linear_to_sm80_fp8_marlin(mod, group_size=dense_gs):
                stats["dense_fp8"] += 1
            continue

        if quant_shared and name.endswith(".mlp.shared_expert"):
            for attr in ("gate_up_proj", "down_proj"):
                sub = getattr(mod, attr, None)
                if sub is not None and quantize_linear_to_sm80_fp8_marlin(
                    sub, group_size=dense_gs
                ):
                    stats["dense_fp8"] += 1
            continue

        if quant_hc and hasattr(mod, "input_mix_weight_down") and hasattr(mod, "input_mix_weight_up"):
            if quantize_gated_residual_fp8_sm80(mod):
                stats["hc_fp8"] += 1

    lm_head = getattr(model, "lm_head", None)
    if lm_head is not None and quantize_linear_to_sm80_fp8_marlin(
        lm_head, group_size=lm_head_gs
    ):
        stats["lm_head_fp8"] += 1

    torch.cuda.empty_cache()
    logger.info("SM80 Qwen4 target optimization applied: %s", stats)
    return stats


def _load_raw_lm_head_from_ckpt(mtp_model: nn.Module) -> Optional[torch.Tensor]:
    """Fallback loader for checkpoint lm_head.weight if draft shard iterator skipped it."""
    import json
    from safetensors import safe_open

    model_dir = getattr(getattr(mtp_model, "config", None), "_name_or_path", None) or os.environ.get(
        "XTS_AUX_MODEL_PATH", ""
    )
    if not model_dir or not os.path.isdir(model_dir):
        return None
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    shard = None
    key = "lm_head.weight"
    if os.path.isfile(idx_path):
        with open(idx_path, "r", encoding="utf-8") as f:
            wm = json.load(f).get("weight_map", {})
        for cand_k in ("lm_head.weight", "model.language_model.lm_head.weight"):
            if cand_k in wm:
                key = cand_k
                shard = os.path.join(model_dir, wm[cand_k])
                break
    if shard is None:
        cand_single = os.path.join(model_dir, "model.safetensors")
        if os.path.isfile(cand_single):
            shard = cand_single
    if shard is None or not os.path.isfile(shard):
        return None
    with safe_open(shard, framework="pt", device="cpu") as sf:
        if key in sf.keys():
            return sf.get_tensor(key)
    return None


@torch.no_grad()
def quantize_qwen4_mtp_sm80(
    mtp_model: nn.Module,
    raw_lm_head_weight: Optional[torch.Tensor] = None,
) -> Dict[str, int]:
    """Quantize MTP draft dense linears, experts (W4A16), HC, and optional private draft lm_head."""
    stats = {"dense_fp8": 0, "mtp_experts_w4": 0, "draft_head_w4": 0, "hc_fp8": 0}
    dense_gs = int(os.environ.get("XTS_SM80_DENSE_GROUPSIZE", "-1"))
    w4_mode = os.environ.get("XTS_SM80_W4_MODE", "nvfp4")
    quant_o_proj = os.environ.get("XTS_SM80_QUANT_O_PROJ", "0") == "1"
    quant_shared = os.environ.get("XTS_SM80_QUANT_SHARED_EXPERT", "0") == "1"
    quant_hc = os.environ.get("XTS_SM80_HC_FP8", "0") == "1"

    inner = getattr(mtp_model, "model", mtp_model)
    for name, mod in inner.named_modules():
        is_target = (
            _DECODER_QKV_RE.search(name) is not None
            or (quant_o_proj and _DECODER_O_RE.search(name) is not None)
        )
        if is_target:
            if quantize_linear_to_sm80_fp8_marlin(mod, group_size=dense_gs):
                stats["dense_fp8"] += 1
            continue

        if quant_shared and name.endswith(".mlp.shared_expert"):
            for attr in ("gate_up_proj", "down_proj"):
                sub = getattr(mod, attr, None)
                if sub is not None and quantize_linear_to_sm80_fp8_marlin(
                    sub, group_size=dense_gs
                ):
                    stats["dense_fp8"] += 1
            continue

        if name.endswith(".mlp.experts") and hasattr(mod, "w13_weight"):
            if quantize_mtp_experts_sm80_w4_marlin(mod, mode=w4_mode, group_size=128):
                stats["mtp_experts_w4"] += 1
            continue

        if quant_hc and hasattr(mod, "input_mix_weight_down") and hasattr(mod, "input_mix_weight_up"):
            if quantize_gated_residual_fp8_sm80(mod):
                stats["hc_fp8"] += 1

    if os.environ.get("XTS_SM80_W4_DRAFT_HEAD", "1") == "1":
        if raw_lm_head_weight is None:
            raw_lm_head_weight = _load_raw_lm_head_from_ckpt(mtp_model)
        lm_head = getattr(mtp_model, "lm_head", None)
        if (
            raw_lm_head_weight is not None
            and lm_head is not None
            and install_sm80_w4_draft_lm_head(
                lm_head, raw_lm_head_weight, mode=w4_mode, group_size=128
            )
        ):
            mtp_model._xts_private_draft_head = True
            stats["draft_head_w4"] += 1
        del raw_lm_head_weight

    torch.cuda.empty_cache()
    logger.info("SM80 Qwen4 MTP optimization applied: %s", stats)
    return stats
