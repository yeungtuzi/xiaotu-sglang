
try:  # QFNMX_BUILD：确认运行中的进程加载的是哪一版源码（防 A/B 跑在旧代码上）
    import hashlib as _qc_h
    import os as _qc_o
    _qc_p = _qc_o.path.abspath(__file__)
    with open(_qc_p, "rb") as _qc_f:
        _qc_sha = _qc_h.sha1(_qc_f.read()).hexdigest()[:12]
    print("[QFNMX_BUILD] hyperconnection %s sha=%s" % (_qc_p, _qc_sha), flush=True)
except Exception:
    pass
from functools import lru_cache
from typing import Optional

import msgspec
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.ops.gemm.hc_mix import (
    _FUSED_MIX_MAX_ROWS,
    fused_hc_mix,
    fused_hc_mix_fold,
    fused_hc_mix_fold_supported,
    fused_hc_mix_supported,
    hc_norm_fold_enabled,
)
from sglang.kernels.ops.gemm.hc_mix_fp8 import (
    fused_hc_mix_fold_fp8,
    fused_hc_mix_fold_fp8_supported,
    fused_hc_mix_fp8,
    fused_hc_mix_fp8_supported,
    fused_hc_mix_fp8_w8a8,
    fused_hc_mix_fp8_w8a8_supported,
)
from sglang.srt.layers.hc_mix_flydsl import (
    flydsl_hc_mix_supported,
    flydsl_hc_mix_weights_supported,
    weight_cache_key,
)
from sglang.srt.utils import is_musa


@lru_cache(None)
def _hc_gate_stream(device: int) -> torch.cuda.Stream:
    return torch.cuda.Stream(device=device)


@lru_cache(None)
def _hc_decode_fusion_enabled() -> bool:
    """Gate the split-gate/apply decode fusion (side-stream gate).

    The kernels are plain CUDA warp code (no tcgen05), so they run on the
    consumer Blackwell (sm_120) family too; they were tuned on sm_100.
    Enabled on both by default; SGLANG_HC_DECODE_FUSION=0 disables it
    everywhere and restores the stock two-kernel combine.
    """
    from sglang.srt.environ import envs

    if not envs.SGLANG_HC_DECODE_FUSION.get():
        return False
    return torch.cuda.get_device_capability()[0] in (10, 12)


class HyperConnectionConfig(msgspec.Struct, frozen=True):
    hc_count: int = 4
    hidden_size: int = 64
    params_dtype: torch.dtype = torch.bfloat16
    mtp_hc: bool = False
    hc_lowrank: int = 16
    rms_norm_eps: float = 1e-6
    hc_per_branch_norm: bool = False


class GroupedGemmaRMSNorm(nn.Module):
    def __init__(
        self, hidden_size: int, eps: float = 1e-6, group_size: Optional[int] = None
    ):
        super().__init__()
        if group_size is not None and hidden_size % group_size != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by group_size ({group_size})"
            )
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps
        self.group_size = group_size
        self.weight.weight_loader = self._weight_loader
        # The JIT kernel requires group_size to be a multiple of 512; this is
        # init-static, so resolve it once here (device/dtype stay per-call).
        effective_group_size = group_size if group_size is not None else hidden_size
        self._jit_group_size = (
            effective_group_size if effective_group_size % 512 == 0 else None
        )

    def _weight_loader(self, param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
        assert param.size() == loaded_weight.size()
        param.data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        import os as _os
        if (
            _os.environ.get("QFNMX_HC_FUSED") == "1"
            and self.group_size is not None
            and x.dim() == 2
            and x.shape[-1] % self.group_size == 0
            and x.dtype == torch.bfloat16
        ):
            try:
                from sglang.kernels.ops.layernorm.hc_fused_musa import (
                    grouped_rmsnorm_musa,
                )
                return grouped_rmsnorm_musa(
                    x, self.weight, x.shape[-1] // self.group_size,
                    self.variance_epsilon,
                )
            except Exception as _e:
                print(f"[QFNMX] fused norm fallback: {_e}", flush=True)
        if (
            self._jit_group_size is not None
            and x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
            and _os.environ.get("QFNMX_GGN_TORCH", "0") != "1"  # 强制纯 torch 参考路径
        ):
            from sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm import (
                grouped_gemma_rmsnorm,
            )

            return grouped_gemma_rmsnorm(
                x, self.weight, self._jit_group_size, self.variance_epsilon
            )
        input_dtype = x.dtype
        x_float = x.float()
        if self.group_size is None:
            variance = x_float.pow(2).mean(dim=-1, keepdim=True)
            x_norm = x_float * torch.rsqrt(variance + self.variance_epsilon)
        else:
            x_grouped = x_float.reshape(
                *x_float.shape[:-1],
                x_float.shape[-1] // self.group_size,
                self.group_size,
            )
            variance = x_grouped.pow(2).mean(dim=-1, keepdim=True)
            x_norm = (
                x_grouped * torch.rsqrt(variance + self.variance_epsilon)
            ).flatten(-2)
        return (x_norm * (1.0 + self.weight.float())).to(input_dtype)


# ===== QFNMX_HC_INJECT：HC combine 门控投影 [1,10240]@[10240,4] 的自研 kernel =====
# 实测（`dev-docs/repro/ar_cpp/test_inject.py`）：厂商 GEMV 242 µs/次（只读 80 KB!），
# 自研 8.3 µs/次（29.4×），逐位一致（max|diff|=0）。线上每次 ~67 µs、每层 2 次 ⇒ 约省 5.7 ms/step。
_QFNMX_HC_INJ = {"lib": None, "buf": {}, "bad": False}


def _qfnmx_hc_inject(normed_residual, block_inject_weight, hc):
    """返回 [1,4] 的 logits（已经除以 hc），失败返回 None 让调用方走 torch。"""
    import ctypes

    import torch

    st = _QFNMX_HC_INJ
    if st["bad"]:
        return None
    try:
        if st["lib"] is None:
            from sglang.srt.hardware_backend.musa.musa_arch import resolve_musa_so

            lib = ctypes.CDLL(resolve_musa_so("libqfnmx_hc.so"))
            lib.qfnmx_hc_inject_run.restype = ctypes.c_int
            lib.qfnmx_hc_inject_run.argtypes = [ctypes.c_uint64] * 4 + [ctypes.c_int] * 2
            st["lib"] = lib
        x = normed_residual
        w = block_inject_weight
        if (
            x.shape[0] != 1
            or w.shape[0] != 4
            or w.shape[1] != x.shape[1]
            or x.shape[1] % 256 != 0
            or x.dtype is not torch.bfloat16
            or w.dtype is not torch.bfloat16
            or not x.is_contiguous()
            or not w.is_contiguous()
        ):
            return None
        key = (x.device, x.shape[1])
        out = st["buf"].get(key)
        if out is None:
            out = torch.empty(4, dtype=torch.float32, device=x.device)
            st["buf"][key] = out
        rc = st["lib"].qfnmx_hc_inject_run(
            torch.musa.current_stream().musa_stream,
            x.data_ptr(), w.data_ptr(), out.data_ptr(), int(x.shape[1]), int(hc),
        )
        if rc != 0:
            st["bad"] = True
            return None
        return out.view(1, 4)
    except Exception:
        st["bad"] = True
        return None


def _qfnmx_hc_inject_gate(normed_residual, block_inject_weight, hc):
    """一次拿到 2*sigmoid(logit/hc)，省掉 Python 侧 sigmoid + mul 两个 kernel。"""
    import ctypes

    import torch

    st = _QFNMX_HC_INJ
    if st["bad"]:
        return None
    try:
        if st["lib"] is None:
            return None
        x = normed_residual
        w = block_inject_weight
        if (
            x.shape[0] != 1
            or w.shape[0] != 4
            or w.shape[1] != x.shape[1]
            or x.shape[1] % 256 != 0
            or x.dtype is not torch.bfloat16
            or w.dtype is not torch.bfloat16
            or not x.is_contiguous()
            or not w.is_contiguous()
        ):
            return None
        key = (x.device, x.shape[1])
        bufs = st.setdefault("gate_buf", {})
        pair = bufs.get(key)
        if pair is None:
            pair = (
                torch.empty(4, dtype=torch.float32, device=x.device),
                torch.empty(4, dtype=torch.float32, device=x.device),
            )
            bufs[key] = pair
            st["lib"].qfnmx_hc_inject_gate_run.restype = ctypes.c_int
            st["lib"].qfnmx_hc_inject_gate_run.argtypes = [ctypes.c_uint64] * 5 + [
                ctypes.c_int
            ] * 2
        rc = st["lib"].qfnmx_hc_inject_gate_run(
            torch.musa.current_stream().musa_stream,
            x.data_ptr(), w.data_ptr(), pair[0].data_ptr(), pair[1].data_ptr(),
            int(x.shape[1]), int(hc),
        )
        if rc != 0:
            return None
        return pair[1].view(1, 4)
    except Exception:
        return None


# ===== QFNMX_HC_DOWN：HC mix 的 down 投影 [1,K]@[K,L]（厂商 GEMV 线上 55 µs，自研 21 µs）=====
_QFNMX_HC_DN = {"lib": None, "buf": {}, "bad": False}


def _qfnmx_hc_down(normed_input, w_down, out_dim):
    """返回 [1, L] float32（未除以 hc、未 silu）；失败返回 None 让调用方走 torch。"""
    import ctypes

    import torch

    st = _QFNMX_HC_DN
    if st["bad"]:
        return None
    try:
        if st["lib"] is None:
            from sglang.srt.hardware_backend.musa.musa_arch import resolve_musa_so

            lib = ctypes.CDLL(resolve_musa_so("libqfnmx_hc.so"))
            lib.qfnmx_hc_down_r1b_run.restype = ctypes.c_int
            lib.qfnmx_hc_down_r1b_run.argtypes = [ctypes.c_uint64] * 4 + [ctypes.c_int] * 2
            st["lib"] = lib
        x, w = normed_input, w_down
        if (
            x.shape[0] != 1
            or w.shape[0] != out_dim
            or w.shape[1] != x.shape[1]
            or x.shape[1] % 256 != 0
            or out_dim % 8 != 0
            or x.dtype is not torch.bfloat16
            or w.dtype is not torch.bfloat16
            or not x.is_contiguous()
            or not w.is_contiguous()
        ):
            return None
        key = (x.device, int(out_dim), int(x.shape[1]))
        buf = st["buf"].get(key)
        if buf is None:
            buf = torch.empty(out_dim, dtype=torch.bfloat16, device=x.device)
            st["buf"][key] = buf
        rc = st["lib"].qfnmx_hc_down_r1b_run(
            torch.musa.current_stream().musa_stream,
            x.data_ptr(), w.data_ptr(), buf.data_ptr(), int(x.shape[1]), int(out_dim),
        )
        if rc != 0:
            st["bad"] = True
            return None
        return buf.view(1, out_dim)
    except Exception:
        st["bad"] = True
        return None


def _qfnmx_hc_zero(x):
    """[1, L] 全零（复用缓冲），诊断 down 投影的耗时占比。"""
    st = _QFNMX_HC_DN
    key = (x.device, 320)
    buf = st["buf"].get(key)
    if buf is None:
        buf = torch.zeros(320, dtype=torch.float32, device=x.device)
        st["buf"][key] = buf
    return buf.view(1, 320)


class HyperConnectionBase(nn.Module):
    def __init__(
        self,
        config: HyperConnectionConfig,
        use_mix: bool = True,
        use_combine: bool = True,
        role: Optional[str] = None,
    ):
        super().__init__()

        self.config = config
        self.hc_count = config.hc_count
        if config.mtp_hc and role is not None and "mtp" in role:
            self.hc_count = self.hc_count + 1
        self.hidden_size = config.hidden_size
        self.params_dtype = config.params_dtype

    def mix(self, hyper_input: torch.Tensor):
        assert hyper_input.shape[-1] == self.hc_count * self.hidden_size
        mixed_input = hyper_input.view(
            *hyper_input.shape[:-1], self.hc_count, self.hidden_size
        ).mean(dim=-2)
        return mixed_input, hyper_input

    def combine(
        self, block_output: torch.Tensor, residual: torch.Tensor
    ) -> torch.Tensor:
        assert residual.shape[-1] == self.hc_count * self.hidden_size
        assert block_output.shape[-1] == self.hidden_size
        residual_reshaped = residual.view(
            *residual.shape[:-1], self.hc_count, self.hidden_size
        )
        combined_output = residual_reshaped + block_output.unsqueeze(-2)
        combined_output = combined_output.view(
            *residual.shape[:-1], self.hc_count * self.hidden_size
        )
        return combined_output


class GatedResidual(HyperConnectionBase):
    def __init__(
        self,
        config: HyperConnectionConfig,
        use_mix: bool = True,
        use_combine: bool = True,
        role: Optional[str] = None,
    ):
        super().__init__(config, use_mix, use_combine, role)

        norm_dim = (
            self.config.hidden_size * self.hc_count
            if self.config.hc_per_branch_norm
            else self.config.hidden_size
        )
        norm_group_size = (
            self.config.hidden_size if self.config.hc_per_branch_norm else None
        )
        self.hc_norm = GroupedGemmaRMSNorm(
            norm_dim, eps=self.config.rms_norm_eps, group_size=norm_group_size
        )

        if use_mix:
            self.input_mix_weight_down = nn.Linear(
                self.hidden_size * self.hc_count,
                self.config.hc_lowrank,
                bias=False,
                dtype=config.params_dtype,
            )
            self.input_mix_weight_up = nn.Linear(
                self.config.hc_lowrank,
                self.hc_count * self.hidden_size,
                bias=False,
                dtype=config.params_dtype,
            )
            lowrank = self.config.hc_lowrank
            self._jit_mix_ok = (
                torch.cuda.is_available()
                # The CuTe split-K pair is tcgen05 (sm_100 family) only.
                and torch.cuda.get_device_capability()[0] == 10
                and (self.hc_count * self.hidden_size) % 2048 == 0
                and self.hidden_size % 8 == 0
                and lowrank > 0
                and lowrank % 8 == 0
            )
            self._mix_up_weight_padded = None
            # Resolved on the first mix(), once the weights are final.
            self._mix_flydsl_ok = None
            self._mix_flydsl_weights = None
            self._mix_flydsl_weight_key = None

        self._gate_stream = None
        if use_combine:
            self.block_inject_weight = nn.Linear(
                self.hidden_size * self.hc_count,
                self.hc_count,
                bias=False,
                dtype=config.params_dtype,
            )
            # hc_combine rejects other shapes; device and dtype are checked per call.
            # 【MUSA 移植补丁 P6b】hyper-connection 的 combine 只有 nvcc JIT 实现
            # （hc_combine/split/fold 全部走 sgl_kernel_jit_hc_combine_*）。MUSA 上
            # 关掉 JIT 快路，让本类自带的纯 torch 实现 `_combine_folded` 接手。
            from sglang.srt.utils import is_musa as _is_musa

            self._jit_combine_ok = (
                not _is_musa()
                and self.hidden_size % 8 == 0
                and (self.hc_count * self.hidden_size) % 2048 == 0
            )
            vecs = self.hc_count * self.hidden_size // 8
            self._split_combine_ok = (
                self._jit_combine_ok
                and vecs % (8 * 160) == 0
                and (self.hidden_size // 8) % (vecs // 8) == 0
            )
            if (
                self.hc_count == 4
                and self.hidden_size == 2560
                and config.hc_per_branch_norm
                and config.params_dtype == torch.bfloat16
                and torch.cuda.is_available()
                and _hc_decode_fusion_enabled()
            ):
                # Create before graph capture; all layers on a device share it.
                self._gate_stream = _hc_gate_stream(torch.cuda.current_device())

        # Norm-weight folding (TileKernels-style): the RMSNorm weight and the
        # per-branch rsqrt factors are folded into the down/inject projections
        # and the gate-apply, so the normed residual is never materialized.
        self._use_mix = use_mix
        self._use_combine = use_combine
        self._norm_fold_ok = (
            use_mix
            and config.hc_per_branch_norm
            and hc_norm_fold_enabled()
            and torch.cuda.is_available()
        )
        self._wn = None
        self._w_down_fold = None
        self._w_inject_fold = None
        # Set by fp8_hc_mix.quantize_hc_mix_to_mxfp8 at load time.
        self._mxfp8_mix = False

        def _mix_compute(
            hyper_input_normed: torch.Tensor,
            input_mix_weight_down: torch.Tensor,
            input_mix_weight_up: torch.Tensor,
            hc: int,
            hs: int,
        ) -> torch.Tensor:
            # QFNMX_HC_TIMER
            import os as _os_hc

            _timed = _os_hc.environ.get("QFNMX_HC_TIMER", "0") == "1"
            if _timed:
                import time as _t_hc

                torch.musa.synchronize()
                _t0_hc = _t_hc.perf_counter()
                _stats = globals().setdefault("_QFNMX_HC_STATS", {"n": 0, "mix": 0.0, "comb": 0.0, "shape": None})
                _stats["shape"] = (
                    tuple(hyper_input_normed.shape),
                    tuple(input_mix_weight_down.shape),
                    tuple(input_mix_weight_up.shape),
                    input_mix_weight_down.dtype,
                )
            # === QFNMX_HC_PAD ===
            # MUSA 实测（本题：down [320,10240] + up [10240,320]，权重 bf16）：
            #   M=4  : 1377 µs/mix  (9.5 GB/s)   ← decode 就是 M=4，厂商 _gemv 退化
            #   M=8  :   36.9 µs/mix (355 GB/s)  ← 37×
            #   M=16 :   37.0 µs/mix (355 GB/s)
            # 把行数补零到 16 再算、算完切回来：低秩两条 GEMM 都是逐行独立，
            # 补零行输出为 0 ⇒ 数值完全不变（只是多读几十 KB 激活）。
            _pad = int(_os_hc.environ.get("QFNMX_HC_PAD", "0") or 0)
            _rows = hyper_input_normed.shape[0]
            if (
                _pad > 0
                and _rows < _pad
                and hyper_input_normed.is_cuda
                and hyper_input_normed.dtype in (torch.bfloat16, torch.float16)
            ):
                _padded = F.pad(hyper_input_normed, (0, 0, 0, _pad - _rows))
                _t = F.silu(F.linear(_padded, input_mix_weight_down) / hc)
                _t = torch.sigmoid(F.linear(_t, input_mix_weight_up))[:_rows]
                input_mix_weight = _t.unflatten(-1, (hc, hs))
                if _os_hct.environ.get("QFNMX_HC_TRITON", "1") == "1":
                    output = _qfnmx_hc_mix_tail_impl(
                        input_mix_weight.reshape(_rows, -1),
                        hyper_input_normed.reshape(_rows, -1),
                        hc,
                        hs,
                    )
                else:
                    output = (
                        input_mix_weight * hyper_input_normed.unflatten(-1, (hc, hs))
                    ).mean(dim=-2)
                if _timed:
                    torch.musa.synchronize()
                    _stats["mix"] += _t_hc.perf_counter() - _t0_hc
                    _stats["n"] += 1
                return output
            # === end QFNMX_HC_PAD ===
            # QFNMX_HC_DOWN：rows=1 时用自研 kernel 取代厂商 GEMV 做 down 投影
            _dn = None
            if _os_hct.environ.get("QFNMX_HC_DOWN", "0") == "1":
                _dn = _qfnmx_hc_down(
                    hyper_input_normed, input_mix_weight_down, input_mix_weight_up.shape[1]
                )
            if _os_hct.environ.get("QFNMX_HC_SKIP_ALL", "0") == "1" and hyper_input_normed.shape[0] == 1:
                # 诊断：整个 mix 跳过（输出错，只测时间）
                return torch.zeros(
                    (1, hyper_input_normed.shape[-1] // hc), dtype=torch.bfloat16,
                    device=hyper_input_normed.device,
                )
            if (
                _os_hct.environ.get("QFNMX_HC_DOWN_ZERO", "0") == "1"
                and input_mix_weight_down.shape[0] == 320
                and hyper_input_normed.shape[0] == 1
            ):
                # 诊断：down 投影置零（输出错，只测时间）
                _z = _qfnmx_hc_zero(hyper_input_normed)
                input_mix_weight = F.linear(F.silu(_z / hc).to(hyper_input_normed.dtype), input_mix_weight_up)
            elif _dn is not None:
                input_mix_weight = F.silu(_dn / hc)
                input_mix_weight = F.linear(input_mix_weight, input_mix_weight_up)
            else:
                input_mix_weight = F.silu(
                    F.linear(hyper_input_normed, input_mix_weight_down) / hc
                )
                input_mix_weight = F.linear(input_mix_weight, input_mix_weight_up)
            input_mix_weight = torch.sigmoid(input_mix_weight)
            input_mix_weight = input_mix_weight.unflatten(-1, (hc, hs))
            if _os_hct.environ.get("QFNMX_HC_TRITON", "1") == "1":
                _rows = input_mix_weight.shape[0]
                output = _qfnmx_hc_mix_tail_impl(
                    input_mix_weight.reshape(_rows, -1),
                    hyper_input_normed.reshape(_rows, -1),
                    hc,
                    hs,
                )
            else:
                output = (
                    input_mix_weight * hyper_input_normed.unflatten(-1, (hc, hs))
                ).mean(dim=-2)
            if _timed:
                torch.musa.synchronize()
                _stats["mix"] += _t_hc.perf_counter() - _t0_hc
                _stats["n"] += 1
                if _stats["n"] % 96 == 0:
                    print(
                        "[QFNMX_HC] n=%d mix=%.1fms shapes=%s"
                        % (_stats["n"], _stats["mix"] * 1e3, _stats["shape"]),
                        flush=True,
                    )
                    _stats["mix"] = 0.0
            return output

        def _combine_compute(
            block_output: torch.Tensor,
            residual: torch.Tensor,
            normed_residual: torch.Tensor,
            block_inject_weight: torch.Tensor,
            hc: int,
            hs: int,
        ) -> torch.Tensor:
            # QFNMX_HC_INJECT：rows=1（decode）时用自研 kernel 取代厂商 GEMV（8.3 vs 242 µs/次）
            _gate = None
            if _os_hct.environ.get("QFNMX_HC_INJECT", "1") == "1":
                _gate = _qfnmx_hc_inject_gate(
                    normed_residual, block_inject_weight, hc
                )
            if _gate is not None:
                block_inject_weight_out = _gate
            else:
                _inj = None
                if _os_hct.environ.get("QFNMX_HC_INJECT", "1") == "1":
                    _inj = _qfnmx_hc_inject(normed_residual, block_inject_weight, hc)
                if _inj is not None:
                    block_inject_weight_out = 2 * torch.sigmoid(_inj)
                else:
                    block_inject_weight_out = 2 * torch.sigmoid(
                        F.linear(normed_residual, block_inject_weight) / hc
                    )
            if _os_hct.environ.get("QFNMX_HC_TRITON", "1") == "1":
                return _qfnmx_hc_combine_impl(
                    residual, block_output, block_inject_weight_out, hc, hs
                )
            R = residual.unflatten(-1, (hc, hs))
            injection = block_output.unsqueeze(-2) * block_inject_weight_out.unsqueeze(
                -1
            )
            return (R + injection).flatten(-2)

        def _mix_folded(
            hyper_input: torch.Tensor,
            w_down_fold: torch.Tensor,
            input_mix_weight_up: torch.Tensor,
            wn: torch.Tensor,
            hc: int,
            hs: int,
            eps: float,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            # Same math as _mix_compute with norm(x) = x * wn * g expanded:
            # per-branch partial down-projections, g applied after the GEMM.
            x3 = hyper_input.unflatten(-1, (hc, hs))
            xf = x3.float()
            g = torch.rsqrt(xf.square().mean(-1) + eps)
            partials = torch.matmul(
                x3.transpose(0, 1),
                w_down_fold.view(w_down_fold.shape[0], hc, hs).permute(1, 2, 0),
            )
            down = torch.einsum("bnl,nb->nl", partials.float(), g) / hc
            h = F.silu(down).to(hyper_input.dtype)
            input_mix_weight = F.linear(h, input_mix_weight_up).unflatten(-1, (hc, hs))
            gate = torch.sigmoid(input_mix_weight)
            output = (gate * (xf * wn.unflatten(-1, (hc, hs)) * g.unsqueeze(-1))).sum(
                dim=-2
            ) / hc
            return output.to(hyper_input.dtype), g

        def _combine_folded(
            block_output: torch.Tensor,
            residual: torch.Tensor,
            g: torch.Tensor,
            w_inject_fold: torch.Tensor,
            hc: int,
            hs: int,
        ) -> torch.Tensor:
            R = residual.unflatten(-1, (hc, hs))
            partials = torch.matmul(
                R.transpose(0, 1), w_inject_fold.view(hc, hc, hs).permute(1, 2, 0)
            )
            gate_in = torch.einsum("bnc,nb->nc", partials.float(), g)
            a = 2 * torch.sigmoid(gate_in / hc)
            return (R + block_output.unsqueeze(-2) * a.unsqueeze(-1)).flatten(-2)

        _compile = (lambda fn: fn) if is_musa() else torch.compile
        self._mix_compute = _compile(_mix_compute)
        self._combine_compute = _compile(_combine_compute)
        self._mix_folded = _compile(_mix_folded)
        self._combine_folded = _compile(_combine_folded)

    def _ensure_fold_weights(self) -> None:
        # First eager call (weights are loaded before any forward), so folding
        # once here is CUDA-graph safe.
        if self._wn is not None:
            return
        wn = (1.0 + self.hc_norm.weight.float()).contiguous()
        self._wn = wn
        if self._use_mix and not self._mxfp8_mix:
            w_down = self.input_mix_weight_down.weight
            self._w_down_fold = (w_down.float() * wn).to(w_down.dtype).contiguous()
        # For _mxfp8_mix modules no BF16 down fold is ever materialized: the
        # fp8 fold kernel applies the gain in-register on the packed tiles.
        if self._use_combine:
            w_inject = self.block_inject_weight.weight
            self._w_inject_fold = (
                (w_inject.float() * wn).to(w_inject.dtype).contiguous()
            )

    def _flydsl_mix_ok(self) -> bool:
        if self._mix_flydsl_ok is None:
            self._mix_flydsl_ok = flydsl_hc_mix_weights_supported(
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.hc_count,
            )
        return self._mix_flydsl_ok

    def mix(
        self,
        hyper_input: torch.Tensor,
        normalized_input: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]:
        assert hyper_input.shape[-1] == self.hc_count * self.hidden_size
        if hyper_input.shape[0] == 0:
            mixed_input = hyper_input.new_empty(
                (*hyper_input.shape[:-1], self.hidden_size), dtype=self.params_dtype
            )
            return mixed_input, (hyper_input, hyper_input, None)

        # The CuTe split-K pair wants the normed residual and only exists on
        # sm_100 at decode sizes; there, keep the unfused norm.
        fold = (
            (self._norm_fold_ok or self._mxfp8_mix)
            and hyper_input.is_cuda
            and hyper_input.dtype in (torch.bfloat16, torch.float16)
            and not (self._jit_mix_ok and hyper_input.shape[0] <= 24)
        )
        if fold:
            self._ensure_fold_weights()
            if self._mxfp8_mix:
                if fused_hc_mix_fold_fp8_supported(
                    hyper_input,
                    self.input_mix_weight_down.weight,
                    self.input_mix_weight_up.weight,
                    getattr(self.input_mix_weight_down, "_mxfp8_scale", None),
                    getattr(self.input_mix_weight_up, "_mxfp8_scale", None),
                ):
                    # Packed MXFP8 fold: no BF16 copy anywhere, RMSNorm gain
                    # applied in-register after the e4m3 descale.
                    mixed_input, norm_g = fused_hc_mix_fold_fp8(
                        hyper_input,
                        self.input_mix_weight_down.weight,
                        self.input_mix_weight_up.weight,
                        self._wn,
                        self.hc_count,
                        self.hidden_size,
                        self.config.rms_norm_eps,
                        getattr(self.input_mix_weight_down, "_mxfp8_scale", None),
                        getattr(self.input_mix_weight_up, "_mxfp8_scale", None),
                    )
                    return mixed_input.to(self.params_dtype), (
                        hyper_input,
                        None,
                        norm_g,
                    )
                # Unsupported (rows/env/cuda-graph-off): fall through to the
                # normed paths below, which dequantize on the fly.
            elif fused_hc_mix_fold_supported(
                hyper_input, self._w_down_fold, self.input_mix_weight_up.weight
            ):
                mixed_input, norm_g = fused_hc_mix_fold(
                    hyper_input,
                    self._w_down_fold,
                    self.input_mix_weight_up.weight,
                    self._wn,
                    self.hc_count,
                    self.hidden_size,
                    self.config.rms_norm_eps,
                )
                return mixed_input.to(self.params_dtype), (hyper_input, None, norm_g)
            else:
                mixed_input, norm_g = self._mix_folded(
                    hyper_input,
                    self._w_down_fold,
                    self.input_mix_weight_up.weight,
                    self._wn,
                    self.hc_count,
                    self.hidden_size,
                    self.config.rms_norm_eps,
                )
                return mixed_input.to(self.params_dtype), (hyper_input, None, norm_g)

        if normalized_input is not None:
            assert self.config.hc_per_branch_norm
            assert normalized_input.shape == hyper_input.shape
            hyper_input_normed = normalized_input
            # QFNMX：normalized_input 是上一层里预算好的 norm；必须等于对当前
            # residual 现场算的 norm，否则就是"跨层/跨请求的陈旧状态"。
            try:
                import os as _qc_os

                if _qc_os.path.exists(
                    "/home/mccuseradmin/s5000/probe/gates/mix_check"
                ):
                    from sglang.srt.layers.moe.qfnmx_layer_ctx import get_layer as _qc_gl3
                    from sglang.srt.layers.qfnmx_causal import cmp as _qc_cmp3
                    import torch as _qc_t3

                    if _qc_gl3() in (0, 1, 2):
                        _fresh = self.hc_norm(hyper_input)
                        _d = float((_fresh.float() - hyper_input_normed.float()).abs().amax())
                        print(
                            "[MIX_CHECK] L%d rows=%d stale_norm_maxdiff=%.3e norm_scale=%.3e"
                            % (_qc_gl3(), int(hyper_input.shape[0]), _d,
                               float(_fresh.float().abs().amax())),
                            flush=True,
                        )
                        _qc_cmp3(3020 + 10 * _qc_gl3(), hyper_input_normed, streams=0)
                        _qc_cmp3(3021 + 10 * _qc_gl3(), _fresh, streams=0)
            except Exception as _qc_e3:
                print("[MIX_CHECK] fail %s" % (_qc_e3,), flush=True)
        elif self.config.hc_per_branch_norm:
            hyper_input_normed = self.hc_norm(hyper_input)
        else:
            hyper_input_normed = self.hc_norm(
                hyper_input.unflatten(-1, (self.hc_count, self.hidden_size))
            ).flatten(-2)
        if self._mxfp8_mix:
            if fused_hc_mix_fp8_supported(
                hyper_input_normed,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                getattr(self.input_mix_weight_down, "_mxfp8_scale", None),
                getattr(self.input_mix_weight_up, "_mxfp8_scale", None),
            ):
                mixed_input = fused_hc_mix_fp8(
                    hyper_input_normed,
                    self.input_mix_weight_down.weight,
                    self.input_mix_weight_up.weight,
                    self.hc_count,
                    self.hidden_size,
                    self.input_mix_weight_down._mxfp8_scale,
                    self.input_mix_weight_up._mxfp8_scale,
                ).to(self.params_dtype)
            elif fused_hc_mix_fp8_w8a8_supported(
                hyper_input_normed,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                getattr(self.input_mix_weight_down, "_mxfp8_scale", None),
                getattr(self.input_mix_weight_up, "_mxfp8_scale", None),
            ):
                # Prefill sizes: activations quantized to MXFP8 on the fly so
                # both mix GEMMs run on fp8 tensor cores (~25% faster mix).
                mixed_input = fused_hc_mix_fp8_w8a8(
                    hyper_input_normed,
                    self.input_mix_weight_down.weight,
                    self.input_mix_weight_down._mxfp8_scale,
                    self.input_mix_weight_up.weight,
                    self.input_mix_weight_up._mxfp8_scale,
                    self.hc_count,
                    self.hidden_size,
                ).to(self.params_dtype)
            else:
                # Prefill / long-batch / CPU / triton-off: dequantize on the
                # fly and keep the torch.compile chain.
                from sglang.srt.layers.fp8_hc_mix import mxfp8_dequantize_to_bf16

                mixed_input = self._mix_compute(
                    hyper_input_normed,
                    mxfp8_dequantize_to_bf16(
                        self.input_mix_weight_down.weight,
                        self.input_mix_weight_down._mxfp8_scale,
                    ),
                    mxfp8_dequantize_to_bf16(
                        self.input_mix_weight_up.weight,
                        self.input_mix_weight_up._mxfp8_scale,
                    ),
                    self.hc_count,
                    self.hidden_size,
                ).to(self.params_dtype)
        elif (
            self._jit_mix_ok
            and hyper_input_normed.is_cuda
            and hyper_input_normed.dtype in (torch.bfloat16, torch.float16)
            and hyper_input_normed.shape[0] <= 24
        ):
            from sglang.kernels.ops.gemm.hc_mix_splitk import (
                hc_mix,
                permute_pad_up_weight,
            )

            if self._mix_up_weight_padded is None:
                self._mix_up_weight_padded = permute_pad_up_weight(
                    self.input_mix_weight_up.weight, self.hc_count
                )
            mixed_input = hc_mix(
                hyper_input_normed,
                self.input_mix_weight_down.weight.data,
                self._mix_up_weight_padded,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        elif flydsl_hc_mix_supported(hyper_input_normed, self._flydsl_mix_ok()):
            from aiter.ops.flydsl.hc_mix import hc_mix, pack_hc_weights

            down = self.input_mix_weight_down.weight
            up = self.input_mix_weight_up.weight
            key = weight_cache_key(down, up)
            if self._mix_flydsl_weight_key != key:
                self._mix_flydsl_weights = pack_hc_weights(down, up, self.hc_count)
                self._mix_flydsl_weight_key = key
            mixed_input = hc_mix(hyper_input_normed, *self._mix_flydsl_weights).to(
                self.params_dtype
            )
        elif fused_hc_mix_supported(
            hyper_input_normed,
            self.input_mix_weight_down.weight,
            self.input_mix_weight_up.weight,
        ):
            mixed_input = fused_hc_mix(
                hyper_input_normed,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        else:
            mixed_input = self._mix_compute(
                hyper_input_normed,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        partials = None
        stream = self._gate_stream
        if (
            stream is not None
            and hyper_input.shape[0] == 1
            and hyper_input.dtype == torch.bfloat16
            and not torch.compiler.is_compiling()
        ):
            from sglang.kernels.ops.elementwise.hc_combine_decode import hc_combine_gate

            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                partials = hc_combine_gate(
                    hyper_input_normed, self.block_inject_weight.weight
                )
            hyper_input_normed.record_stream(stream)
        return mixed_input, (hyper_input, hyper_input_normed, partials)

    def combine_and_normalize(
        self,
        block_output: torch.Tensor,
        residuals: tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]],
        next_norm: Optional[GroupedGemmaRMSNorm],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Return the residual and its next HC normalization explicitly.

        The BF16 combine result is retained before calculating the next norm.
        Callers must only pass the norm when no PLE or other update intervenes.
        """
        hyper_input, _, partials = residuals
        if (
            partials is not None
            and partials.ndim == 3
            and next_norm is not None
            and next_norm.group_size == self.hidden_size
            and next_norm.weight.dtype == torch.bfloat16
            and block_output.dtype == torch.bfloat16
        ):
            from sglang.kernels.ops.elementwise.hc_combine_decode import (
                hc_combine_apply_norm,
            )

            current = torch.cuda.current_stream()
            current.wait_stream(self._gate_stream)
            partials.record_stream(current)
            return hc_combine_apply_norm(
                block_output,
                hyper_input,
                partials,
                next_norm.weight,
                next_norm.variance_epsilon,
            )
        return self.combine(block_output, residuals), None

    def combine(
        self,
        block_output: torch.Tensor,
        residuals: tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]],
    ) -> torch.Tensor:
        hyper_input, hyper_input_normed, state = residuals
        # Two features share the third residuals slot: the norm-fold path
        # carries per-branch rsqrt factors shaped [rows, hc], while the
        # decode gate fusion carries gate partials shaped [rows, hc, rank].
        norm_g = partials = None
        if state is not None:
            if state.ndim == 2:
                norm_g = state
            else:
                partials = state
        import os as _os
        if (
            _os.environ.get("QFNMX_HC_FUSED") == "1"
            and partials is None
            and hyper_input_normed is not None
            and block_output.dtype == torch.bfloat16
            and hyper_input.dtype == torch.bfloat16
        ):
            try:
                from sglang.kernels.ops.layernorm.hc_fused_musa import (
                    hc_combine_inject_musa,
                )
                return hc_combine_inject_musa(
                    block_output, hyper_input,
                    self.block_inject_weight.weight, hyper_input_normed,
                    self.hc_count,
                )
            except Exception as _e:
                print(f"[QFNMX] fused combine fallback: {_e}", flush=True)
        if partials is not None:
            from sglang.kernels.ops.elementwise.hc_combine_decode import (
                hc_combine_apply,
            )

            current = torch.cuda.current_stream()
            current.wait_stream(self._gate_stream)
            partials.record_stream(current)
            return hc_combine_apply(block_output, hyper_input, partials)
        assert hyper_input.shape[-1] == self.hc_count * self.hidden_size
        assert block_output.shape[-1] == self.hidden_size
        if block_output.shape[0] == 0:
            return hyper_input.to(self.params_dtype)

        if norm_g is not None:
            self._ensure_fold_weights()
            if (
                self._jit_combine_ok
                and block_output.is_cuda
                and block_output.dtype in (torch.bfloat16, torch.float16)
                and hyper_input.dtype == block_output.dtype
                and self._w_inject_fold.dtype == block_output.dtype
            ):
                from sglang.kernels.ops.elementwise.hc_combine import (
                    hc_combine_fold,
                    hc_combine_split_fold,
                )

                if self._split_combine_ok and block_output.shape[0] <= 32:
                    return hc_combine_split_fold(
                        block_output,
                        hyper_input,
                        norm_g,
                        self._w_inject_fold,
                        self.hc_count,
                        self.hidden_size,
                    )
                return hc_combine_fold(
                    block_output,
                    hyper_input,
                    norm_g,
                    self._w_inject_fold,
                    self.hc_count,
                    self.hidden_size,
                )
            return self._combine_folded(
                block_output,
                hyper_input,
                norm_g,
                self._w_inject_fold,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)

        if (
            self._jit_combine_ok
            and block_output.is_cuda
            and block_output.dtype in (torch.bfloat16, torch.float16)
            and hyper_input.dtype == block_output.dtype
            and hyper_input_normed.dtype == block_output.dtype
            and self.block_inject_weight.weight.dtype == block_output.dtype
        ):
            if self._split_combine_ok and block_output.shape[0] <= 32:
                from sglang.kernels.ops.elementwise.hc_combine import (
                    hc_combine_split,
                )

                return hc_combine_split(
                    block_output,
                    hyper_input,
                    hyper_input_normed,
                    self.block_inject_weight.weight.data,
                    self.hc_count,
                    self.hidden_size,
                )
            from sglang.kernels.ops.elementwise.hc_combine import hc_combine

            return hc_combine(
                block_output,
                hyper_input,
                hyper_input_normed,
                self.block_inject_weight.weight,
                self.hc_count,
                self.hidden_size,
            )

        updated_residuals = self._combine_compute(
            block_output,
            hyper_input,
            hyper_input_normed,
            self.block_inject_weight.weight,
            self.hc_count,
            self.hidden_size,
        ).to(self.params_dtype)
        return updated_residuals


# ================= QFNMX_HC_TRITON =================
import os as _os_hct

import triton as _tlh
import triton.language as _tlh_l


@_tlh.jit
def _qfnmx_hc_mix_tail(M, H, OUT, hs, hc: _tlh_l.constexpr, BLOCK: _tlh_l.constexpr):
    row = _tlh_l.program_id(0)
    blk = _tlh_l.program_id(1)
    offs = blk * BLOCK + _tlh_l.arange(0, BLOCK)
    mask = offs < hs
    acc = _tlh_l.zeros((BLOCK,), _tlh_l.float32)
    for g in _tlh_l.static_range(hc):
        idx = row * (hc * hs) + g * hs + offs
        m = _tlh_l.load(M + idx, mask=mask, other=0.0).to(_tlh_l.float32)
        h = _tlh_l.load(H + idx, mask=mask, other=0.0).to(_tlh_l.float32)
        acc += m * h  # QFNMX_HC_FIX: 与 torch 分支 (m*h).mean(-2) 严格一致
    _tlh_l.store(OUT + row * hs + offs, (acc / hc).to(OUT.dtype.element_ty), mask=mask)


@_tlh.jit
def _qfnmx_hc_combine(RES, BO, BW, OUT, hs, hc: _tlh_l.constexpr, BLOCK: _tlh_l.constexpr):
    row = _tlh_l.program_id(0)
    blk = _tlh_l.program_id(1)
    offs = blk * BLOCK + _tlh_l.arange(0, BLOCK)
    mask = offs < hs
    bo = _tlh_l.load(BO + row * hs + offs, mask=mask, other=0.0).to(_tlh_l.float32)
    for g in _tlh_l.static_range(hc):
        idx = row * (hc * hs) + g * hs + offs
        r = _tlh_l.load(RES + idx, mask=mask, other=0.0).to(_tlh_l.float32)
        w = _tlh_l.load(BW + row * hc + g).to(_tlh_l.float32)
        _tlh_l.store(OUT + idx, (r + bo * w).to(OUT.dtype.element_ty), mask=mask)


def _qfnmx_hc_mix_tail_impl(m, h, hc, hs):
    rows = m.shape[0]
    out = torch.empty((rows, hs), dtype=h.dtype, device=h.device)
    _qfnmx_hc_mix_tail[(rows, (hs + 1023) // 1024)](m, h, out, hs, hc, BLOCK=1024)
    return out


def _qfnmx_hc_combine_impl(residual, bo, bw, hc, hs):
    rows = residual.shape[0]
    out = torch.empty_like(residual)
    _qfnmx_hc_combine[(rows, (hs + 1023) // 1024)](
        residual, bo, bw, out, hs, hc, BLOCK=1024
    )
    return out
# =============== end QFNMX_HC_TRITON ===============
