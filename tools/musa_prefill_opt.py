"""MUSA S5000 prefill optimizations for DeepSeek-V4.1-Flash (ds41f).

Hot-toggleable via /h/probe/xts_env (read dynamically through qfnmx_cpu_moe._env):
  - FAST_BLK32=1 (default 1): Replace 22-32 TFLOPS Triton W8A8 block-[32,32] FP8
    GEMM with on-the-fly BF16 weight dequant + vendor BF16 F.linear (340-403 TFLOPS,
    ~13-16x faster, 0 extra VRAM). Set FAST_BLK32=2 for Hopper-exact input FP8
    quant-dequant semantics; FAST_BLK32=0 restores original Triton path.
  - MUSA_MHC=1 (default 1): Replace unfused PyTorch FP32 mHC fallbacks on MUSA
    (caused by torch.version.cuda is None / is_blackwell == False):
      1) post(): use repo's Triton mhc_post_split_h (724 ms -> 24 ms, -2.68 GiB peak).
      2) _mix_stats_impl(): single-pass Triton rsqrt + cached bf16x2 compensated
         torch.mm(..., out_dtype=fp32) (178 ms -> 26 ms, max_diff < 8e-4).
"""
from __future__ import annotations

import os
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_INSTALLED = False
_MHC_W_CACHE: dict[tuple, torch.Tensor] = {}
_STATS = {"blk32_fast": 0, "blk32_fb": 0, "mhc_post": 0, "mhc_mix": 0}


def _get_env(name: str, default: str = "1") -> str:
    try:
        from sglang.srt.layers.moe.qfnmx_cpu_moe import _env as _qenv
        v = _qenv(name, default)
        return str(v) if v is not None else default
    except Exception:
        return os.environ.get("XTS_" + name, default)


@triton.jit
def _row_rsqrt_bf16_kernel(
    X_ptr,
    Out_ptr,
    K: tl.constexpr,
    EPS: tl.constexpr,
    BK: tl.constexpr,
):
    row = tl.program_id(0)
    sq = 0.0
    base = X_ptr + row * K
    for k0 in range(0, K, BK):
        offs = k0 + tl.arange(0, BK)
        x = tl.load(base + offs).to(tl.float32)
        sq += tl.sum(x * x, axis=0)
    tl.store(Out_ptr + row, tl.rsqrt(sq / K + EPS))


def _get_bf16x2_weight_t(fn: torch.Tensor) -> torch.Tensor:
    """Cache [K, 2*N] bf16 compensated weight (w_hi, w_lo) for exact FP32 dot."""
    key = (int(fn.data_ptr()), tuple(fn.shape), str(fn.device))
    hit = _MHC_W_CACHE.get(key)
    if hit is not None:
        return hit
    w_hi = fn.bfloat16()
    w_lo = (fn - w_hi.float()).bfloat16()
    w_cat_t = torch.cat([w_hi, w_lo], dim=0).t().contiguous()  # [K, 48]
    _MHC_W_CACHE[key] = w_cat_t
    return w_cat_t


def _fast_blk32_dequant_linear(
    input_2d: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    mode: str,
) -> torch.Tensor:
    """On-the-fly BF16 dequant of [N, K] block-[32,32] FP8 weight + vendor F.linear."""
    n, k = weight.shape
    w_bf16 = (
        weight.to(torch.bfloat16).view(n // 32, 32, k // 32, 32)
        * weight_scale.to(torch.bfloat16)[:, None, :, None]
    ).view(n, k)
    if mode == "2":
        from sglang.kernels.ops.quantization.fp8_kernel import (
            dequant_group_fp8_to_bf16,
            sglang_per_token_group_quant_fp8,
        )
        q_in, x_sc = sglang_per_token_group_quant_fp8(
            input_2d, 32, scale_ue8m0=True
        )
        x_eff = dequant_group_fp8_to_bf16(q_in, x_sc)
    else:
        x_eff = input_2d
    return F.linear(x_eff, w_bf16, bias)


def _can_use_fast_blk32(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    block_size,
    min_tokens: int,
) -> bool:
    if not isinstance(x, torch.Tensor):
        return False
    if x.dtype != torch.bfloat16:
        return False
    m = x.numel() // x.shape[-1]
    if m < min_tokens:
        return False
    if list(block_size) != [32, 32]:
        return False
    if weight.dtype != torch.float8_e4m3fn or weight.ndim != 2:
        return False
    n, k = weight.shape
    if (n % 32) != 0 or (k % 32) != 0:
        return False
    if weight_scale.ndim != 2 or weight_scale.shape != (n // 32, k // 32):
        return False
    return True


def install() -> None:
    """Idempotently install MUSA prefill optimizations (hot-toggleable via xts_env)."""
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True

    # 1. Dense W8A8 block-[32,32] FP8 -> on-the-fly BF16 dequant + vendor F.linear
    try:
        from sglang.srt.layers.quantization import fp8 as _fp8_mod
        from sglang.srt.layers.quantization import fp8_utils as _fp8_utils

        _orig_apply = _fp8_mod.Fp8LinearMethod.apply

        def _fast_fp8_apply(self, layer, x, bias=None):
            mode = _get_env("FAST_BLK32", "1")
            if (
                mode in ("1", "2")
                and getattr(self, "block_quant", False)
                and not getattr(self, "use_npu_block_fp8", False)
                and not isinstance(x, tuple)
            ):
                min_t = int(_get_env("FAST_BLK32_MIN_T", "64"))
                w = getattr(layer, "weight", None)
                ws = getattr(layer, "weight_scale_inv", None)
                bs = getattr(self, "weight_block_size", None)
                if (
                    w is not None
                    and ws is not None
                    and bs is not None
                    and _can_use_fast_blk32(x, w, ws, bs, min_t)
                ):
                    orig_shape = [*x.shape[:-1], w.shape[0]]
                    x2d = x.reshape(-1, x.shape[-1])
                    out = _fast_blk32_dequant_linear(x2d, w, ws, bias, mode)
                    _STATS["blk32_fast"] += 1
                    return out.view(*orig_shape)
            _STATS["blk32_fb"] += 1
            return _orig_apply(self, layer, x, bias=bias)

        _fp8_mod.Fp8LinearMethod.apply = _fast_fp8_apply

        _orig_triton_lin = _fp8_utils.triton_w8a8_block_fp8_linear

        def _fast_triton_w8a8_block_fp8_linear(
            input,
            weight,
            block_size,
            weight_scale,
            input_scale=None,
            bias=None,
            act_scale_ue8m0=False,
            weight_bf16=None,
        ):
            mode = _get_env("FAST_BLK32", "1")
            if (
                mode in ("1", "2")
                and input_scale is None
                and weight_bf16 is None
                and _can_use_fast_blk32(
                    input,
                    weight,
                    weight_scale,
                    block_size,
                    int(_get_env("FAST_BLK32_MIN_T", "64")),
                )
            ):
                orig_shape = [*input.shape[:-1], weight.shape[0]]
                x2d = input.reshape(-1, input.shape[-1])
                out = _fast_blk32_dequant_linear(x2d, weight, weight_scale, bias, mode)
                _STATS["blk32_fast"] += 1
                return out.view(*orig_shape)
            return _orig_triton_lin(
                input,
                weight,
                block_size,
                weight_scale,
                input_scale=input_scale,
                bias=bias,
                act_scale_ue8m0=act_scale_ue8m0,
                weight_bf16=weight_bf16,
            )

        _fp8_utils.triton_w8a8_block_fp8_linear = _fast_triton_w8a8_block_fp8_linear
        print("[musa-opt] installed FAST_BLK32 hook on Fp8LinearMethod.apply + triton_w8a8_block_fp8_linear", flush=True)
    except Exception as _e:
        print(f"[musa-opt] FAST_BLK32 install skipped: {type(_e).__name__}: {_e}", flush=True)

    # 2. mHC fast kernels on MUSA (post + mix_stats)
    try:
        from sglang.srt.models import deepseek_v4_mhc as _mhc_mod
        from sglang.kernels.ops.layernorm.mhc_post_split_h import mhc_post_split_h
        from sglang.kernels.ops.layernorm.mhc import hc_split_sinkhorn

        _orig_post = _mhc_mod.post
        _nan_post_seq = [0]

        def _fast_mhc_post(cfg, x, residual, post_mix, comb):
            if (
                _get_env("MUSA_MHC", "1") == "1"
                and x.shape[0] > 0
                and cfg.mult == 4
                and x.dtype == torch.bfloat16
                and residual.dtype == torch.bfloat16
                and post_mix.dtype == torch.float32
                and comb.dtype == torch.float32
                and residual.shape == (x.shape[0], 4, x.shape[1])
            ):
                _STATS["mhc_post"] += 1
                res = mhc_post_split_h(
                    x.contiguous(),
                    residual.contiguous(),
                    post_mix.contiguous(),
                    comb.contiguous(),
                )
            else:
                res = _orig_post(cfg, x, residual, post_mix, comb)
            if _get_env("NAN_PROBE", "0") == "1" and x.shape[0] >= 128:
                _k = _nan_post_seq[0]
                _nan_post_seq[0] = _k + 1
                if _k < 10:
                    xn = int(torch.isnan(x).sum().item())
                    rn = int(torch.isnan(residual).sum().item())
                    on = int(torch.isnan(res).sum().item())
                    pn = int(torch.isnan(post_mix).sum().item())
                    cn = int(torch.isnan(comb).sum().item())
                    xmx = float(x.abs().max().item()) if x.numel() else 0.0
                    omx = float(res.abs().max().item()) if res.numel() else 0.0
                    print(f"[nan-probe] mhc_post#{_k} T={x.shape[0]} x_nan={xn} res_in_nan={rn} pm_nan={pn} cb_nan={cn} out_nan={on} x_max={xmx:.3g} out_max={omx:.3g}", flush=True)
            elif _nan_post_seq[0] != 0 and _get_env("NAN_PROBE", "0") != "1":
                _nan_post_seq[0] = 0
            return res

        _mhc_mod.post = _fast_mhc_post

        _orig_mix_stats_impl = _mhc_mod._mix_stats_impl

        def _fast_mix_stats_impl(hc, x):
            if (
                _get_env("MUSA_MHC", "1") == "1"
                and x.dtype == torch.bfloat16
                and hc.cfg.mult == 4
                and x.shape[0] >= 32
                and hc.fn.ndim == 2
                and hc.fn.shape[0] == 24
                and hc.fn.dtype == torch.float32
            ):
                cfg = hc.cfg
                x_flat = x.reshape(x.shape[0], -1).contiguous()
                T, K = x_flat.shape
                if K % 1024 == 0:
                    rsqrt = torch.empty((T, 1), dtype=torch.float32, device=x.device)
                    _row_rsqrt_bf16_kernel[(T,)](
                        x_flat, rsqrt, K, float(cfg.rms_eps), 1024, num_warps=4
                    )
                    w_cat_t = _get_bf16x2_weight_t(hc.fn)
                    y2 = torch.mm(x_flat, w_cat_t, out_dtype=torch.float32)
                    mixes = ((y2[:, :24] + y2[:, 24:]) * rsqrt).unsqueeze(1)
                    pre, post_out, comb = hc_split_sinkhorn(
                        mixes,
                        hc.scale,
                        hc.base,
                        cfg.mult,
                        cfg.sinkhorn_iters,
                        cfg.eps,
                    )
                    _STATS["mhc_mix"] += 1
                    return pre.squeeze(1), post_out.squeeze(1), comb.squeeze(1)
            return _orig_mix_stats_impl(hc, x)

        _mhc_mod._mix_stats_impl = _fast_mix_stats_impl
        print("[musa-opt] installed MUSA_MHC hooks (mhc_post_split_h + bf16x2 mix_stats)", flush=True)
    except Exception as _e:
        print(f"[musa-opt] MUSA_MHC install skipped: {type(_e).__name__}: {_e}", flush=True)
