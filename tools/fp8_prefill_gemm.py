"""Custom MP31 TME+SQMMA Block-Scaling FP8 Prefill Linear for DeepSeek-V4.1-Flash.

Uses the compiled C-ABI MUTLASS extension `_mp31_fp8_block_gemm.so` together with
a fused Triton column-major activation quantizer and one-time in-place [32,32] -> [128,GK]
weight re-scaling so dense prefill projections run natively in FP8 (~330-490 TFLOPS)
while eliminating the ~10.9 GiB BF16 weight cache.
"""
from __future__ import annotations

import ctypes
import os
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

_LIB = None
_LIB_TRIED = False
_WS_BUF: Optional[torch.Tensor] = None
_WS_CACHE: dict[tuple[int, int, int, int], int] = {}
_QUANT_BUFS: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
_ROW_QUANT_BUFS: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
_OUT_BUFS: dict[str, torch.Tensor] = {}

_SO_CANDIDATES = (
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "_mp31_fp8_block_gemm.so"),
    "/h/sglang-qsa/python/sglang/srt/layers/moe/_mp31_fp8_block_gemm.so",
)

# Mode table: (mode_id, BM, BN, GN, GK)
_MODES = {
    0: (256, 256, 128, 512),
    1: (128, 256, 128, 512),
    2: (256, 256, 128, 256),
    3: (256, 256, 128, 768),
    4: (256, 256, 128, 1280),
}


def load_lib():
    global _LIB, _LIB_TRIED
    if _LIB_TRIED:
        return _LIB
    _LIB_TRIED = True
    for p in _SO_CANDIDATES:
        if os.path.exists(p):
            try:
                lib = ctypes.CDLL(p)
                lib.mp31_fp8_block_gemm_ws_size.argtypes = [
                    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int
                ]
                lib.mp31_fp8_block_gemm_ws_size.restype = ctypes.c_size_t
                lib.mp31_fp8_block_gemm_bf16.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_void_p,
                ]
                lib.mp31_fp8_block_gemm_bf16.restype = ctypes.c_int
                lib.mp31_quant_act_colmajor_bf16.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_void_p,
                ]
                lib.mp31_quant_act_colmajor_bf16.restype = ctypes.c_int
                lib.mp31_quant_act_rowwise_bf16.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_void_p,
                ]
                lib.mp31_quant_act_rowwise_bf16.restype = ctypes.c_int
                lib.mp31_fp8_blk32_smallm_bf16.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_void_p,
                ]
                lib.mp31_fp8_blk32_smallm_bf16.restype = ctypes.c_int
                lib.mp31_fp8_linear_bf16.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_void_p,
                ]
                lib.mp31_fp8_linear_bf16.restype = ctypes.c_int
                lib.mp31_hot_split_group.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_void_p,
                ]
                lib.mp31_hot_split_group.restype = ctypes.c_int
                lib.mp31_hot_experts_forward_f32.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_float,
                    ctypes.c_void_p,
                ]
                lib.mp31_hot_experts_forward_f32.restype = ctypes.c_int
                _LIB = lib
                return _LIB
            except Exception as exc:
                print(f"[mp31-fp8] failed loading {p}: {exc}", flush=True)
    return None


def is_available() -> bool:
    return load_lib() is not None


def select_mode(n: int, k: int, prefer_finer: bool = False) -> Optional[Tuple[int, int, int, int, int]]:
    """Select (mode_id, BM, BN, GN, GK) for an [N, K] dense FP8 linear projection."""
    if (n % 128) != 0 or (k % 256) != 0 or n < 256:
        return None
    if prefer_finer:
        mode_id = 2  # (1, 128, 256) universal for K % 256 == 0
    elif n < 1024 and (k % 512) == 0:
        mode_id = 1  # (128x256x128, GK=512) best for narrow N like wkv N=512
    elif k == 1280:
        mode_id = 4  # (256x256x64, GK=1280) best for wq_b / indexer.wq_b
    elif (k % 512) == 0:
        mode_id = 0  # (256x256x64, GK=512)
    elif (k % 768) == 0:
        mode_id = 3  # (256x256x64, GK=768) for sh_w2 K=2304
    else:
        mode_id = 2  # (256x256x64, GK=256)
    bm, bn, gn, gk = _MODES[mode_id]
    return mode_id, bm, bn, gn, gk


@triton.jit
def _quant_act_colmajor_fp8_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    stride_xm,
    M,
    K: tl.constexpr,
    M_PAD,
    GK: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_g = tl.program_id(1)
    if pid_m >= M:
        tl.store(s_ptr + pid_g * M_PAD + pid_m, 1.0)
        return
    x_base = x_ptr + pid_m * stride_xm + pid_g * GK
    q_base = q_ptr + pid_m * K + pid_g * GK

    amax = 0.0
    for k0 in range(0, GK, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        m = offs < GK
        xv = tl.load(x_base + offs, mask=m, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(xv), axis=0))
    sc = tl.maximum(amax / 448.0, 1e-12)
    tl.store(s_ptr + pid_g * M_PAD + pid_m, sc)

    inv_sc = 1.0 / sc
    for k0 in range(0, GK, BLOCK_K):
        offs = k0 + tl.arange(0, BLOCK_K)
        m = offs < GK
        xv = tl.load(x_base + offs, mask=m, other=0.0).to(tl.float32)
        qv = tl.minimum(tl.maximum(xv * inv_sc, -448.0), 448.0)
        tl.store(q_base + offs, qv.to(tl.float8e4nv), mask=m)


def _get_quant_bufs(device: torch.device, m: int, k: int, m_pad: int, ng: int) -> tuple[torch.Tensor, torch.Tensor]:
    dev_key = str(device)
    need_q = m * k
    need_s = ng * m_pad
    bufs = _QUANT_BUFS.get(dev_key)
    if bufs is None or bufs[0].numel() < need_q or bufs[1].numel() < need_s:
        cap_q = max(need_q, 8192 * 8192)
        cap_s = max(need_s, (8192 // 256) * 8192)
        bufs = (
            torch.empty(cap_q, dtype=torch.float8_e4m3fn, device=device),
            torch.empty(cap_s, dtype=torch.float32, device=device),
        )
        _QUANT_BUFS[dev_key] = bufs
    return bufs[0][:need_q].view(m, k), bufs[1][:need_s].view(ng, m_pad)


def _get_row_quant_bufs(device: torch.device, m: int, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    dev_key = str(device)
    need_q = m * k
    bufs = _ROW_QUANT_BUFS.get(dev_key)
    if bufs is None or bufs[0].numel() < need_q or bufs[1].numel() < m:
        cap_q = max(need_q, 8192 * 1280)
        cap_s = max(m, 8192)
        bufs = (
            torch.empty(cap_q, dtype=torch.float8_e4m3fn, device=device),
            torch.empty(cap_s, dtype=torch.float32, device=device),
        )
        _ROW_QUANT_BUFS[dev_key] = bufs
    return bufs[0][:need_q].view(m, k), bufs[1][:m].view(m, 1)


def quantize_act_colmajor(
    x_2d: torch.Tensor, bm: int, gk: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize [M, K] bfloat16 -> q [M, K] e4m3fn + sa [K//GK, M_PAD] float32 ColMajor."""
    m, k = x_2d.shape
    m_pad = ((m + bm - 1) // bm) * bm
    ng = k // gk
    q_out, s_out = _get_quant_bufs(x_2d.device, m, k, m_pad, ng)
    lib = load_lib()
    if lib is not None:
        stream_ptr = int(torch.musa.current_stream(x_2d.device).musa_stream)
        rc = int(
            lib.mp31_quant_act_colmajor_bf16(
                int(x_2d.data_ptr()),
                int(q_out.data_ptr()),
                int(s_out.data_ptr()),
                int(x_2d.stride(0)),
                int(m),
                int(k),
                int(m_pad),
                int(gk),
                stream_ptr,
            )
        )
        if rc == 0:
            return q_out, s_out
    block_k = 512 if gk >= 512 else 256
    _quant_act_colmajor_fp8_kernel[(m_pad, ng)](
        x_2d,
        q_out,
        s_out,
        x_2d.stride(0),
        m,
        k,
        m_pad,
        gk,
        block_k,
        num_warps=4,
    )
    return q_out, s_out


def _scale_to_f32(ws: torch.Tensor) -> torch.Tensor:
    if str(ws.dtype) == "torch.float8_e8m0fnu":
        return (ws.view(torch.uint8).to(torch.int32) << 23).view(torch.float32)
    return ws.float()


@torch.no_grad()
def prepare_fp8_weight(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bm: int,
    bn: int,
    gn: int,
    gk: int,
    mode_id: int,
    inplace: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, dict]:
    """Re-scale [N, K] block-[32,32] FP8 weight to [gn=128, gk] for MUTLASS.

    If inplace=True, updates `weight` in-place (zero extra weight VRAM) and also
    updates `weight_scale` so decode FP8 GEMV & BF16 fallback stay 100% consistent.
    Returns (w_fp8, sb_colmajor_f32, meta_dict).
    """
    n, k = weight.shape
    n_pad = ((n + bn - 1) // bn) * bn
    ns_pad = n_pad // gn
    nb_n = n // gn
    nb_k = k // gk

    ws_f32 = _scale_to_f32(weight_scale)
    sb_grid = torch.ones((nb_k, ns_pad), dtype=torch.float32, device=weight.device)
    w_dst = weight if inplace else torch.empty_like(weight)

    # Process along N in <= 2048-row slabs to bound transient fp32 peak memory (< 80 MB)
    slab_n = max(gn, ((2048 // gn) * gn))
    k_sub = gk // 32
    n_sub = gn // 32
    for n0 in range(0, n, slab_n):
        n1 = min(n, n0 + slab_n)
        bn0 = n0 // gn
        bn_cnt = (n1 - n0) // gn
        ws_slab = ws_f32[n0 // 32 : n1 // 32].view(bn_cnt, n_sub, nb_k, k_sub)
        w_real = (
            weight[n0:n1].float().view(bn_cnt, n_sub, 32, nb_k, k_sub, 32)
            * ws_slab[:, :, None, :, :, None]
        ).view(bn_cnt, gn, nb_k, gk)
        amax = w_real.abs().amax(dim=(1, 3)).clamp(min=1e-12)  # [bn_cnt, nb_k]
        s_new = amax / 448.0
        w_q = (w_real / s_new[:, None, :, None]).to(torch.float8_e4m3fn).view(n1 - n0, k)
        w_dst[n0:n1].copy_(w_q)
        sb_grid[:, bn0 : bn0 + bn_cnt].copy_(s_new.t())

    if inplace and weight_scale.shape == (n // 32, k // 32):
        # Keep weight_scale_inv in sync so decode FP8 GEMV and BF16 fallback remain exact!
        s_exp = (
            sb_grid[:, :nb_n]
            .t()
            .contiguous()[:, None, :, None]
            .expand(nb_n, n_sub, nb_k, k_sub)
            .reshape(n // 32, k // 32)
        )
        if str(weight_scale.dtype) != "torch.float8_e8m0fnu":
            weight_scale.copy_(s_exp.to(weight_scale.dtype))

    meta = {"mode": mode_id, "bm": bm, "bn": bn, "gn": gn, "gk": gk, "n": n, "k": k}
    if k == gk:
        # K == GK (e.g. wq_b K=1280): single K-group lets torch._scaled_mm reuse the exact same
        # in-place w_dst at ~596 TFLOPS with zero extra weight memory.
        meta["sb_row"] = sb_grid[0, :nb_n].repeat_interleave(gn).view(1, n).contiguous()
        meta["w_t"] = w_dst.t()
    return w_dst, sb_grid.contiguous(), meta


def _get_workspace(need_bytes: int, device: torch.device) -> Optional[torch.Tensor]:
    global _WS_BUF
    if need_bytes <= 0:
        return None
    if _WS_BUF is None or _WS_BUF.numel() < need_bytes or _WS_BUF.device != device:
        _WS_BUF = torch.empty(max(need_bytes, 32 << 20), dtype=torch.uint8, device=device)
    return _WS_BUF


def mp31_fp8_linear(
    x_2d: torch.Tensor,
    w_fp8: torch.Tensor,
    sb_col: torch.Tensor,
    mode_id: int,
    bm: int,
    gk: int,
    bias: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    meta: Optional[dict] = None,
) -> torch.Tensor:
    lib = load_lib()
    if lib is None:
        raise RuntimeError("_mp31_fp8_block_gemm.so not loaded")
    m, k = x_2d.shape
    n, wk = w_fp8.shape
    assert k == wk
    stream_ptr = int(torch.musa.current_stream(x_2d.device).musa_stream)

    if meta is not None and meta.get("sb_row") is not None and k == gk:
        q_row, s_row = _get_row_quant_bufs(x_2d.device, m, k)
        rc_rw = int(
            lib.mp31_quant_act_rowwise_bf16(
                int(x_2d.data_ptr()),
                int(q_row.data_ptr()),
                int(s_row.data_ptr()),
                int(x_2d.stride(0)),
                int(m),
                int(k),
                stream_ptr,
            )
        )
        if rc_rw == 0:
            w_t = meta.get("w_t")
            if w_t is None:
                w_t = w_fp8.t()
            res = torch._scaled_mm(
                q_row,
                w_t,
                scale_a=s_row,
                scale_b=meta["sb_row"],
                out_dtype=torch.bfloat16,
            )
            if bias is not None:
                res.add_(bias)
            if out is not None:
                out.copy_(res)
                return out
            return res

    ws_key = (m, n, k, mode_id)
    ws_bytes = _WS_CACHE.get(ws_key)
    if ws_bytes is None:
        ws_bytes = int(lib.mp31_fp8_block_gemm_ws_size(m, n, k, mode_id))
        _WS_CACHE[ws_key] = ws_bytes
    ws_buf = _get_workspace(ws_bytes, x_2d.device)
    ws_ptr = int(ws_buf.data_ptr()) if ws_buf is not None else 0

    m_pad = ((m + bm - 1) // bm) * bm
    ng = k // gk
    q_a, s_a = _get_quant_bufs(x_2d.device, m, k, m_pad, ng)
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x_2d.device)

    rc = int(
        lib.mp31_fp8_linear_bf16(
            int(x_2d.data_ptr()),
            int(w_fp8.data_ptr()),
            int(q_a.data_ptr()),
            int(s_a.data_ptr()),
            int(sb_col.data_ptr()),
            int(out.data_ptr()),
            ws_ptr,
            ws_bytes,
            int(x_2d.stride(0)),
            int(m),
            int(n),
            int(k),
            int(bm),
            int(gk),
            int(mode_id),
            stream_ptr,
        )
    )
    if rc == -1:
        q_a, s_a = quantize_act_colmajor(x_2d, bm, gk)
        rc = int(
            lib.mp31_fp8_block_gemm_bf16(
                int(q_a.data_ptr()),
                int(w_fp8.data_ptr()),
                int(s_a.data_ptr()),
                int(sb_col.data_ptr()),
                int(out.data_ptr()),
                ws_ptr,
                ws_bytes,
                m,
                n,
                k,
                mode_id,
                stream_ptr,
            )
        )
    if rc != 0:
        raise RuntimeError(f"mp31_fp8_block_gemm_bf16 failed rc={rc} shape=({m},{n},{k}) mode={mode_id}")
    if bias is not None:
        out.add_(bias)
    return out


def mp31_fp8_blk32_smallm(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Native MUSA M=1..8 block-[32,32] FP8 GEMV/Small-M. Safe inside torch.musa.graph."""
    lib = load_lib()
    if lib is None:
        return None
    m, k = x_2d.shape
    n, wk = weight.shape
    if k != wk or m < 1 or m > 8 or (n % 32) != 0 or (k % 256) != 0:
        return None
    if weight_scale.dtype != torch.float32 or not weight_scale.is_contiguous():
        return None
    if not x_2d.is_contiguous() or not weight.is_contiguous():
        return None
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x_2d.device)
    stream_ptr = int(torch.musa.current_stream(x_2d.device).musa_stream)
    rc = int(
        lib.mp31_fp8_blk32_smallm_bf16(
            int(x_2d.data_ptr()),
            int(weight.data_ptr()),
            int(weight_scale.data_ptr()),
            int(out.data_ptr()),
            int(m),
            int(n),
            int(k),
            int(x_2d.stride(0)),
            int(weight.stride(0)),
            int(weight_scale.stride(0)),
            int(out.stride(0)),
            stream_ptr,
        )
    )
    if rc != 0:
        return None
    if bias is not None:
        out.add_(bias)
    return out
