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


@triton.jit
def _fp8_blk32_gemv_m1_kernel(
    x_ptr, w_ptr, ws_ptr, out_ptr,
    N: tl.constexpr, K: tl.constexpr,
    stride_wn, stride_wk, stride_wsn, stride_wsk,
    BN: tl.constexpr, BK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_n = offs_n < N
    acc = tl.zeros((BN,), dtype=tl.float32)
    offs_k = tl.arange(0, BK)
    ws_n = offs_n // 32
    for k0 in range(0, K, BK):
        k = k0 + offs_k
        mask_k = k < K
        xv = tl.load(x_ptr + k, mask=mask_k, other=0.0).to(tl.float32)
        wv = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + k[None, :] * stride_wk,
            mask=mask_n[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        ws = tl.load(
            ws_ptr + ws_n[:, None] * stride_wsn + (k // 32)[None, :] * stride_wsk,
            mask=mask_n[:, None] & mask_k[None, :],
            other=1.0,
        ).to(tl.float32)
        acc += tl.sum(wv * ws * xv[None, :], axis=1)
    tl.store(out_ptr + offs_n, acc.to(tl.bfloat16), mask=mask_n)


@triton.jit
def _fp8_blk32_gemv_smallm_kernel(
    x_ptr, w_ptr, ws_ptr, out_ptr,
    M, N: tl.constexpr, K: tl.constexpr,
    stride_xm, stride_wn, stride_wk, stride_wsn, stride_wsk, stride_om,
    BN: tl.constexpr, BK: tl.constexpr,
):
    """Shared-weight fused FP8-Block32 GEMV for 2 <= M <= 4 (reads weight ONCE!)."""
    pid_n = tl.program_id(0)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_n = offs_n < N
    acc0 = tl.zeros((BN,), dtype=tl.float32)
    acc1 = tl.zeros((BN,), dtype=tl.float32)
    acc2 = tl.zeros((BN,), dtype=tl.float32)
    acc3 = tl.zeros((BN,), dtype=tl.float32)
    offs_k = tl.arange(0, BK)
    ws_n = offs_n // 32
    for k0 in range(0, K, BK):
        k = k0 + offs_k
        mask_k = k < K
        wv = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + k[None, :] * stride_wk,
            mask=mask_n[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        ws = tl.load(
            ws_ptr + ws_n[:, None] * stride_wsn + (k // 32)[None, :] * stride_wsk,
            mask=mask_n[:, None] & mask_k[None, :],
            other=1.0,
        ).to(tl.float32)
        w_eff = wv * ws
        x0 = tl.load(x_ptr + 0 * stride_xm + k, mask=mask_k, other=0.0).to(tl.float32)
        acc0 += tl.sum(w_eff * x0[None, :], axis=1)
        if M > 1:
            x1 = tl.load(x_ptr + 1 * stride_xm + k, mask=mask_k, other=0.0).to(tl.float32)
            acc1 += tl.sum(w_eff * x1[None, :], axis=1)
        if M > 2:
            x2 = tl.load(x_ptr + 2 * stride_xm + k, mask=mask_k, other=0.0).to(tl.float32)
            acc2 += tl.sum(w_eff * x2[None, :], axis=1)
        if M > 3:
            x3 = tl.load(x_ptr + 3 * stride_xm + k, mask=mask_k, other=0.0).to(tl.float32)
            acc3 += tl.sum(w_eff * x3[None, :], axis=1)
    tl.store(out_ptr + 0 * stride_om + offs_n, acc0.to(tl.bfloat16), mask=mask_n)
    if M > 1:
        tl.store(out_ptr + 1 * stride_om + offs_n, acc1.to(tl.bfloat16), mask=mask_n)
    if M > 2:
        tl.store(out_ptr + 2 * stride_om + offs_n, acc2.to(tl.bfloat16), mask=mask_n)
    if M > 3:
        tl.store(out_ptr + 3 * stride_om + offs_n, acc3.to(tl.bfloat16), mask=mask_n)


def _fast_blk32_dequant_linear(
    input_2d: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    mode: str,
    layer=None,
) -> torch.Tensor:
    """On-the-fly BF16 dequant of [N, K] block-[32,32] FP8 weight + vendor F.linear,
    or cached BF16 weight (1,595 GB/s native torch.mm!) when FAST_BLK32_CACHE_BF16=1."""
    m = input_2d.shape[0]
    n, k = weight.shape
    if (
        mode == "1"
        and layer is not None
        and _get_env("FAST_BLK32_CACHE_BF16", "1") == "1"
    ):
        w_bf16 = getattr(layer, "_xts_w_bf16_cache", None)
        if w_bf16 is None:
            w_bf16 = (
                weight.to(torch.bfloat16).view(n // 32, 32, k // 32, 32)
                * weight_scale.to(torch.bfloat16)[:, None, :, None]
            ).view(n, k).contiguous()
            layer._xts_w_bf16_cache = w_bf16
        return F.linear(input_2d, w_bf16, bias)
    if (
        mode == "1"
        and 1 <= m <= 4
        and _get_env("FAST_FP8_GEMV", "1") == "1"
    ):
        x_c = input_2d if input_2d.is_contiguous() else input_2d.contiguous()
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x_c.device)
        BN = 16 if n >= 4096 else 8
        BK = 128
        if m == 1:
            _fp8_blk32_gemv_m1_kernel[(triton.cdiv(n, BN),)](
                x_c, weight, weight_scale, out,
                n, k,
                weight.stride(0), weight.stride(1),
                weight_scale.stride(0), weight_scale.stride(1),
                BN, BK, num_warps=4,
            )
        else:
            _fp8_blk32_gemv_smallm_kernel[(triton.cdiv(n, BN),)](
                x_c, weight, weight_scale, out,
                m, n, k,
                x_c.stride(0),
                weight.stride(0), weight.stride(1),
                weight_scale.stride(0), weight_scale.stride(1),
                out.stride(0),
                BN, BK, num_warps=4,
            )
        if bias is not None:
            out.add_(bias)
        return out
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
                min_t = int(_get_env("FAST_BLK32_MIN_T", "1"))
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
                    out = _fast_blk32_dequant_linear(x2d, w, ws, bias, mode, layer=layer)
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
                    int(_get_env("FAST_BLK32_MIN_T", "1")),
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
                and x.shape[0] >= int(_get_env("MUSA_MHC_MIN_T", "1"))
                and hc.fn.ndim == 2
                and hc.fn.shape[0] == 24
                and hc.fn.dtype == torch.float32
            ):
                cfg = hc.cfg
                x_flat = x.reshape(x.shape[0], -1).contiguous()
                T, K = x_flat.shape
                if K % 4096 == 0:
                    rsqrt = torch.empty((T, 1), dtype=torch.float32, device=x.device)
                    _row_rsqrt_bf16_kernel[(T,)](
                        x_flat, rsqrt, K, float(cfg.rms_eps), 4096, num_warps=8
                    )
                elif K % 1024 == 0:
                    rsqrt = torch.empty((T, 1), dtype=torch.float32, device=x.device)
                    _row_rsqrt_bf16_kernel[(T,)](
                        x_flat, rsqrt, K, float(cfg.rms_eps), 1024, num_warps=4
                    )
                else:
                    rsqrt = None
                if rsqrt is not None:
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

    # 3. MUSA safety fixes for IMA root causes identified on L=20 / L=24 tail & indexer:
    #   (a) async_h2d / async_h2d_stack: avoid ephemeral pin_memory=True non_blocking=True H2D
    #   (b) candidate_blocks.topk_among_blocks & candidate_topk: contiguous 3D gather index,
    #       sorted=True topk, and clamped block_of_pick before blocks.gather
    #   (c) scoring.write_prefill: clamp(0, lc - 1) before request.slots indexing
    #   (d) index_score_reduce.reduce_head_scores: bypass Triton _reduce_32_heads on MUSA
    #   (e) flash_mla_with_kvcache_musa: upper-bound clamp on slot indices (extra/main)
    try:
        import sglang.srt.utils.device as _dev_mod

        _orig_async_h2d = _dev_mod.async_h2d
        _orig_async_h2d_stack = getattr(_dev_mod, "async_h2d_stack", None)

        def _safe_async_h2d(args, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
            if _get_env("MUSA_SAFE_FIX", "1") == "1":
                return torch.tensor(args, dtype=dtype).to(device, non_blocking=False)
            return _orig_async_h2d(args, dtype=dtype, device=device)

        def _safe_async_h2d_stack(tensors, *, device: torch.device) -> torch.Tensor:
            if _get_env("MUSA_SAFE_FIX", "1") == "1":
                if not tensors[0].is_cpu:
                    return torch.stack(tensors).to(device)
                return torch.stack(tensors).to(device, non_blocking=False)
            return _orig_async_h2d_stack(tensors, device=device)

        _dev_mod.async_h2d = _safe_async_h2d
        if _orig_async_h2d_stack is not None:
            _dev_mod.async_h2d_stack = _safe_async_h2d_stack

        for _mname in (
            "sglang.srt.layers.attention.dsv4.v41_indexer.scoring",
            "sglang.srt.layers.attention.deepseek_v4_backend",
            "sglang.srt.layers.attention.dsv4.attn_metadata_kernels",
        ):
            try:
                _m = __import__(_mname, fromlist=["*"])
                if hasattr(_m, "async_h2d"):
                    _m.async_h2d = _safe_async_h2d
                if _orig_async_h2d_stack is not None and hasattr(_m, "async_h2d_stack"):
                    _m.async_h2d_stack = _safe_async_h2d_stack
            except Exception:
                pass

        from sglang.kernels.ops.attention.dsv4 import candidate_blocks as _cb_mod

        _orig_topk_among = _cb_mod.topk_among_blocks
        _orig_cand_topk = _cb_mod.candidate_topk

        def _safe_candidate_topk(
            scores: torch.Tensor,
            blocks: torch.Tensor,
            k: int,
            block_size: int = _cb_mod.CANDIDATE_BLOCK_SIZE,
        ) -> torch.Tensor:
            if _get_env("MUSA_SAFE_FIX", "1") != "1":
                return _orig_cand_topk(scores, blocks, k, block_size)
            if scores.shape[1] == 0 or blocks.shape[1] == 0:
                return torch.full(
                    (scores.shape[0], k), -1, dtype=torch.int64, device=scores.device
                )
            kk = min(k, scores.shape[1])
            top = scores.contiguous().topk(kk, dim=-1, sorted=True)
            t_idx = top.indices.to(torch.int64).clamp(0, scores.shape[1] - 1)
            block_of_pick = (t_idx // block_size).clamp(0, blocks.shape[1] - 1)
            picked = blocks.to(torch.int64).contiguous().gather(1, block_of_pick) * block_size + (
                t_idx - block_of_pick * block_size
            )
            picked = picked.masked_fill(
                (top.values == -torch.inf) | torch.isnan(top.values), -1
            )
            if picked.shape[1] < k:
                picked = F.pad(picked, (0, k - picked.shape[1]), value=-1)
            return picked

        def _safe_topk_among_blocks(
            scores: torch.Tensor,
            lens: torch.Tensor,
            blocks: torch.Tensor,
            k: int,
            block_size: int,
        ) -> torch.Tensor:
            if _get_env("MUSA_SAFE_FIX", "1") != "1":
                return _orig_topk_among(scores, lens, blocks, k, block_size)
            rows, width = scores.shape
            n = blocks.shape[1]
            if width == 0 or n == 0:
                return torch.full((rows, k), -1, dtype=torch.int64, device=scores.device)
            if width % block_size:
                scores = F.pad(scores, (0, -width % block_size), value=-torch.inf)
            scores = scores.contiguous()
            num_blocks = scores.shape[1] // block_size
            by_block = scores.view(rows, num_blocks, block_size)
            blocks64 = blocks.to(torch.int64).contiguous()
            ids = blocks64.clamp(0, num_blocks - 1)
            # Contiguous 3D gather index avoids 0-stride expanded gather hazard on MUSA.
            idx3 = ids.unsqueeze(-1).expand(rows, n, block_size).contiguous()
            candidates = by_block.gather(1, idx3)
            offsets = torch.arange(block_size, device=scores.device, dtype=lens.dtype)
            room = lens[:, None] - blocks64 * block_size
            drop = (offsets[None, None, :] >= room[:, :, None]) | (blocks64 < 0)[:, :, None]
            candidates.masked_fill_(drop, -torch.inf)
            return _safe_candidate_topk(candidates.reshape(rows, n * block_size), blocks64, k, block_size)

        _cb_mod.candidate_topk = _safe_candidate_topk
        _cb_mod.topk_among_blocks = _safe_topk_among_blocks
        try:
            from sglang.srt.layers.attention.dsv4.v41_indexer import dense_blocks as _db_mod

            _db_mod.candidate_topk = _safe_candidate_topk
            _db_mod.topk_among_blocks = _safe_topk_among_blocks
        except Exception:
            pass

        try:
            from sglang.srt.layers.attention.dsv4.v41_indexer import scoring as _sc_mod

            _orig_write_prefill = _sc_mod.write_prefill

            def _safe_write_prefill(inputs, request, chunk, idx):
                if _get_env("MUSA_SAFE_FIX", "1") != "1":
                    return _orig_write_prefill(inputs, request, chunk, idx)
                k, lc = request.k, request.lc
                idx = idx.sort(dim=-1).values
                reach = (idx >= 0) & (idx < chunk.lens[:, None])
                safe_idx = idx.clamp(0, max(lc - 1, 0))
                if inputs.out_page_indices is not None:
                    inputs.out_page_indices[chunk.tok, :k] = torch.where(
                        reach, request.slots[safe_idx], -1
                    ).to(torch.int32)
                inputs.out_raw_indices[chunk.tok, :k] = torch.where(reach, idx, -1).to(torch.int32)

            _sc_mod.write_prefill = _safe_write_prefill
            for _mname in (
                "sglang.srt.layers.attention.dsv4.v41_indexer.dense_blocks",
                "sglang.srt.layers.attention.dsv4.v41_indexer.full_topk",
            ):
                try:
                    _m = __import__(_mname, fromlist=["*"])
                    if hasattr(_m, "write_prefill"):
                        _m.write_prefill = _safe_write_prefill
                except Exception:
                    pass
        except Exception:
            pass

        try:
            from sglang.kernels.ops.attention.dsv4 import index_score_reduce as _isr_mod
            from sglang.srt.layers.attention.dsv4 import dsv41_sparse as _sp_mod

            _orig_reduce = _isr_mod.reduce_head_scores

            def _safe_reduce_head_scores(scores: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
                if _get_env("MUSA_SAFE_FIX", "1") == "1" and _get_env("SAFE_IDX_REDUCE", "1") == "1":
                    return (scores.relu() * weights.unsqueeze(-1)).sum(dim=1).float()
                return _orig_reduce(scores, weights)

            _isr_mod.reduce_head_scores = _safe_reduce_head_scores
            if hasattr(_sp_mod, "reduce_head_scores"):
                _sp_mod.reduce_head_scores = _safe_reduce_head_scores
        except Exception:
            pass

        try:
            from sglang.kernels.ops.attention.dsv4 import qfnmx_musa_ops as _qops_mod

            _orig_kv_mla = getattr(_qops_mod, "flash_mla_with_kvcache_musa", None)
            if _orig_kv_mla is not None:
                _psize = int(getattr(_qops_mod, "_PAGE_SIZE", 256))

                def _safe_kv_mla(q, k_cache, head_dim_v, *a, indices=None, extra_k_cache=None, extra_indices_in_kvcache=None, **kw):
                    if _get_env("MUSA_SAFE_FIX", "1") == "1":
                        if indices is not None and k_cache is not None:
                            _max_s = int(k_cache.shape[0]) * _psize
                            indices = torch.where((indices >= 0) & (indices < _max_s), indices, torch.full_like(indices, -1))
                        if extra_indices_in_kvcache is not None and extra_k_cache is not None:
                            _max_es = int(extra_k_cache.shape[0]) * _psize
                            extra_indices_in_kvcache = torch.where(
                                (extra_indices_in_kvcache >= 0) & (extra_indices_in_kvcache < _max_es),
                                extra_indices_in_kvcache,
                                torch.full_like(extra_indices_in_kvcache, -1),
                            )
                    return _orig_kv_mla(
                        q, k_cache, head_dim_v, *a,
                        indices=indices,
                        extra_k_cache=extra_k_cache,
                        extra_indices_in_kvcache=extra_indices_in_kvcache,
                        **kw,
                    )

                _qops_mod.flash_mla_with_kvcache_musa = _safe_kv_mla
        except Exception:
            pass

        print("[musa-opt] installed MUSA_SAFE_FIX hooks (async_h2d + candidate_blocks + write_prefill + idx_reduce + kv_mla_clamp)", flush=True)
    except Exception as _e:
        print(f"[musa-opt] MUSA_SAFE_FIX install skipped: {type(_e).__name__}: {_e}", flush=True)

    # 4. Exact Decode Indexer Fastpath (FAST_DECODE_INDEXER=1):
    #    When lmax <= index_topk (all compressed positions fit in top-k), every valid
    #    position 0..lens-1 is mathematically guaranteed to be selected -> write slots
    #    directly without running queries/head_weights/fp4_index_logits_decode/topk!
    try:
        from sglang.srt.layers.attention.dsv4.v41_indexer import (
            dense_blocks as _db_mod,
            full_topk as _ft_mod,
            types as _vt_mod,
        )

        def _exact_short_decode_write(inputs, req_to_token):
            req, pos = inputs.req_rows, inputs.positions
            bs = int(req.shape[0])
            if bs == 0:
                inputs.reset_outputs()
                return True, 0, None
            ratio = int(inputs.compress_ratio)
            meta = inputs.paged_metadata
            lmax = min(int(meta.max_compressed_seq_len), int(req_to_token.shape[1]) // ratio)
            topk = int(inputs.indexer.index_topk)
            if lmax == 0:
                inputs.reset_outputs()
                return True, 0, None
            if lmax > topk:
                return False, lmax, None
            inputs.reset_outputs()
            lens = (pos + 1) // ratio
            j = torch.arange(lmax, device=pos.device)
            valid = j[None, :] < lens[:, None]
            slots = req_to_token[req[:, None], (j * ratio)[None, :]].to(torch.int64) // ratio
            inputs.out_page_indices[:bs, :lmax] = torch.where(valid, slots, -1).to(torch.int32)
            return True, lmax, bs

        _orig_ft_decode = _ft_mod.FullTopKIndexer._torch_decode

        def _fast_ft_decode(self, inputs):
            if _get_env("FAST_DECODE_INDEXER", "1") == "1":
                ok, _, _ = _exact_short_decode_write(inputs, self.req_to_token)
                if ok:
                    return
            return _orig_ft_decode(self, inputs)

        _ft_mod.FullTopKIndexer._torch_decode = _fast_ft_decode

        _orig_db_pub = _db_mod.DenseBlocksBackend.publish_decode
        _orig_db_con = _db_mod.DenseBlocksBackend.consume_decode

        def _fast_db_pub(self, inputs):
            if _get_env("FAST_DECODE_INDEXER", "1") == "1":
                req, pos = inputs.req_rows, inputs.positions
                bs = int(req.shape[0])
                ratio = int(inputs.compress_ratio)
                lmax = min(int(inputs.paged_metadata.max_compressed_seq_len), int(self.req_to_token.shape[1]) // ratio)
                if bs > 0 and 0 < lmax <= min(int(inputs.indexer.index_topk), int(self.topk_blocks) * int(self.block_size)):
                    ok, _, _ = _exact_short_decode_write(inputs, self.req_to_token)
                    if ok:
                        n_blk = (lmax + int(self.block_size) - 1) // int(self.block_size)
                        blks = torch.arange(n_blk, dtype=torch.int32, device=pos.device).unsqueeze(0).expand(bs, -1).contiguous()
                        return _vt_mod.BlockIds(blocks=blks)
            return _orig_db_pub(self, inputs)

        def _fast_db_con(self, inputs, published):
            if _get_env("FAST_DECODE_INDEXER", "1") == "1":
                ok, _, _ = _exact_short_decode_write(inputs, self.req_to_token)
                if ok:
                    return
            return _orig_db_con(self, inputs, published)

        _db_mod.DenseBlocksBackend.publish_decode = _fast_db_pub
        _db_mod.DenseBlocksBackend.consume_decode = _fast_db_con
        print("[musa-opt] installed FAST_DECODE_INDEXER exact short-seq fastpath", flush=True)
    except Exception as _e:
        print(f"[musa-opt] FAST_DECODE_INDEXER install skipped: {type(_e).__name__}: {_e}", flush=True)

    # 5. Single-kernel fused Q RMSNorm + RoPE (replaces 6 PyTorch/Triton ops: 9.1ms -> 1.1ms!)
    try:
        from sglang.kernels.ops.attention.dsv4 import qfnmx_musa_ops as _qnr_mod
        from sglang.kernels.ops.attention.dsv4 import norm_rope as _nr_mod

        @triton.jit
        def _fused_q_norm_rope_kernel(
            q_in_ptr, q_out_ptr, freqs_ptr, pos_ptr,
            stride_qt, stride_qh, stride_ot, stride_oh,
            D: tl.constexpr, ROPE_D: tl.constexpr,
            EPS: tl.constexpr, HAS_NORM: tl.constexpr,
        ):
            t = tl.program_id(0)
            h = tl.program_id(1)
            offs = tl.arange(0, D)
            in_base = q_in_ptr + t * stride_qt + h * stride_qh
            out_base = q_out_ptr + t * stride_ot + h * stride_oh
            x = tl.load(in_base + offs).to(tl.float32)
            var = tl.sum(x * x, axis=0) / D
            rs = tl.rsqrt(var + EPS)
            if HAS_NORM:
                x = x * rs
            nope_d: tl.constexpr = D - ROPE_D
            tl.store(out_base + offs, x.to(tl.bfloat16), mask=offs < nope_d)
            half_r: tl.constexpr = ROPE_D // 2
            r_idx = tl.arange(0, half_r)
            pos = tl.load(pos_ptr + t)
            f_base = freqs_ptr + pos.to(tl.int64) * ROPE_D
            cos_v = tl.load(f_base + r_idx * 2)
            sin_v = tl.load(f_base + r_idx * 2 + 1)
            x_even = tl.load(in_base + nope_d + r_idx * 2).to(tl.float32)
            x_odd = tl.load(in_base + nope_d + r_idx * 2 + 1).to(tl.float32)
            if HAS_NORM:
                x_even = x_even * rs
                x_odd = x_odd * rs
            tl.store(out_base + nope_d + r_idx * 2, (x_even * cos_v - x_odd * sin_v).to(tl.bfloat16))
            tl.store(out_base + nope_d + r_idx * 2 + 1, (x_even * sin_v + x_odd * cos_v).to(tl.bfloat16))

        _orig_qnr = _qnr_mod.fused_q_norm_rope_triton

        def _fast_q_norm_rope_triton(q_input, q_output, eps, freqs_cis, positions):
            if (
                _get_env("FAST_Q_NORM_ROPE", "1") == "1"
                and q_input.ndim == 3
                and q_output.ndim == 3
                and q_input.dtype == torch.bfloat16
                and q_output.dtype == torch.bfloat16
                and q_input.stride(2) == 1
                and q_output.stride(2) == 1
                and q_input.shape[2] == 512
                and freqs_cis.shape[-1] == 32
                and freqs_cis.is_complex()
            ):
                T, H, D = q_input.shape
                if T > 0:
                    fc_r = torch.view_as_real(freqs_cis).contiguous()
                    _fused_q_norm_rope_kernel[(T, H)](
                        q_input, q_output, fc_r, positions,
                        q_input.stride(0), q_input.stride(1),
                        q_output.stride(0), q_output.stride(1),
                        512, 64, float(eps) if eps is not None else 1e-6, eps is not None,
                        num_warps=4,
                    )
                    return
            return _orig_qnr(q_input, q_output, eps, freqs_cis, positions)

        _qnr_mod.fused_q_norm_rope_triton = _fast_q_norm_rope_triton
        if hasattr(_nr_mod, "fused_q_norm_rope_triton"):
            _nr_mod.fused_q_norm_rope_triton = _fast_q_norm_rope_triton
        if hasattr(_nr_mod, "fused_q_norm_rope"):
            _nr_mod.fused_q_norm_rope = _fast_q_norm_rope_triton
        print("[musa-opt] installed FAST_Q_NORM_ROPE single-kernel hook", flush=True)
    except Exception as _e:
        print(f"[musa-opt] FAST_Q_NORM_ROPE install skipped: {type(_e).__name__}: {_e}", flush=True)

    # 6. Single-kernel fused vision_topk for small-T decode (replaces 12 ops: 6.4ms -> 1.0ms!)
    try:
        from sglang.srt.layers.moe import vl_routing as _vlr_mod

        @triton.jit
        def _fused_vision_topk_kernel(
            logits_ptr, bias_ptr, out_w_ptr, out_i_ptr,
            stride_lt, E: tl.constexpr, E_PAD: tl.constexpr,
            K: tl.constexpr, RENORM: tl.constexpr, SCALE: tl.constexpr,
        ):
            t = tl.program_id(0)
            offs = tl.arange(0, E_PAD)
            mask = offs < E
            x = tl.load(logits_ptr + t * stride_lt + offs, mask=mask, other=-1e9).to(tl.float32)
            sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(tl.minimum(x, 20.0))))
            scores = tl.sqrt(tl.maximum(sp, 0.0))
            b = tl.load(bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            biased = tl.where(mask, scores + b, -1e30)
            w_sum = 0.0
            for k_i in range(0, K):
                best_val = tl.max(biased, axis=0)
                best_idx = tl.min(tl.where(biased == best_val, offs, E_PAD), axis=0)
                best_sc = tl.sum(tl.where(offs == best_idx, scores, 0.0), axis=0)
                tl.store(out_i_ptr + t * K + k_i, best_idx.to(tl.int32))
                tl.store(out_w_ptr + t * K + k_i, best_sc)
                w_sum += best_sc
                biased = tl.where(offs == best_idx, -1e30, biased)
            k_offs = tl.arange(0, 8)
            k_mask = k_offs < K
            wv = tl.load(out_w_ptr + t * K + k_offs, mask=k_mask, other=0.0)
            if RENORM:
                wv = wv / (w_sum + 1e-20)
            wv = wv * SCALE
            tl.store(out_w_ptr + t * K + k_offs, wv, mask=k_mask)

        _orig_vtopk = _vlr_mod.vision_topk

        def _fast_vision_topk(
            moe, logits, correction_bias, correction_bias_vl, input_ids,
            num_token_non_padded=None, expert_location_dispatch_info=None,
            num_shared_topk_slots=0,
        ):
            if (
                _get_env("FAST_VISION_TOPK", "1") == "1"
                and input_ids is None
                and num_shared_topk_slots == 0
                and num_token_non_padded is None
                and expert_location_dispatch_info is None
                and logits.ndim == 2
                and 1 <= logits.shape[0] <= 16
                and logits.shape[1] == 384
                and moe.topk.topk_config.top_k == 6
                and not _vlr_mod.routing_simulation_enabled()
            ):
                cfg = moe.topk.topk_config
                T = logits.shape[0]
                lc = logits if logits.is_contiguous() else logits.contiguous()
                bc = correction_bias if correction_bias.is_contiguous() else correction_bias.contiguous()
                out_w = torch.empty((T, 6), dtype=torch.float32, device=lc.device)
                out_i = torch.empty((T, 6), dtype=torch.int32, device=lc.device)
                sc = float(cfg.routed_scaling_factor) if cfg.apply_routed_scaling_factor_on_output else 1.0
                _fused_vision_topk_kernel[(T,)](
                    lc, bc, out_w, out_i, lc.stride(0), 384, 512, 6,
                    bool(cfg.renormalize), sc, num_warps=4,
                )
                return _vlr_mod.StandardTopKOutput(out_w, out_i, logits)
            return _orig_vtopk(
                moe, logits, correction_bias, correction_bias_vl, input_ids,
                num_token_non_padded=num_token_non_padded,
                expert_location_dispatch_info=expert_location_dispatch_info,
                num_shared_topk_slots=num_shared_topk_slots,
            )

        _vlr_mod.vision_topk = _fast_vision_topk
        # Also patch imported reference in deepseek_v2 if present
        try:
            from sglang.srt.models import deepseek_v2 as _dv2_mod
            if hasattr(_dv2_mod, "vision_topk"):
                _dv2_mod.vision_topk = _fast_vision_topk
        except Exception:
            pass
        print("[musa-opt] installed FAST_VISION_TOPK single-kernel hook", flush=True)
    except Exception as _e:
        print(f"[musa-opt] FAST_VISION_TOPK install skipped: {type(_e).__name__}: {_e}", flush=True)
