"""J407：带状/分块 MLA（tl.dot 版）—— 结构对齐标准 flash-attention。

关键约束（MUSA）：共享内存上限 192 KB，所以
  - 窗口分块 BW=64（V tile 64×512 bf16 = 64 KB，唯一的大块）
  - QK 的 d 维按 BD=64 分块累加（K tile 只有 64×64×2 = 8 KB）
  - acc 保持完整 [HB, D] 在寄存器里（HB=4 → 4×512×4 = 8 KB）
  - num_stages=1（否则 V tile 会被双缓冲，翻倍到 128 KB）

支持任意 C（索引可以是连续窗口，也可以是 C=640 那种 gap≈13.5 的规则 stride），
因为 K/V 都是**按索引 gather 整行**，行内 512 个元素仍然连续。
"""
import sys
import time

import torch
import triton
import triton.language as tl

sys.path.insert(0, "/h/shim")

from vllm.v1.attention.backends.mla.sparse_mla_kernels import (
    accumulate_indexed_sparse_mla_attention_chunk as ref,
)


@triton.jit
def _flash_band_kernel(
    q_ptr, k_ptr, indices_ptr, lens_ptr,
    max_score_ptr, denom_ptr, acc_ptr,
    H: tl.constexpr, D: tl.constexpr, C: tl.constexpr,
    scale,
    stride_q_t, stride_q_h, stride_q_d: tl.constexpr,
    stride_kv_t, stride_kv_d: tl.constexpr,
    stride_idx_t, stride_idx_c: tl.constexpr,
    stride_st_t, stride_st_h: tl.constexpr,
    stride_acc_t, stride_acc_h, stride_acc_d: tl.constexpr,
    HB: tl.constexpr, BW: tl.constexpr, BD: tl.constexpr,
):
    t = tl.program_id(0)
    hb = tl.program_id(1)
    heads = hb * HB + tl.arange(0, HB)
    L = tl.load(lens_ptr + t).to(tl.int32)

    q_base = q_ptr + t * stride_q_t + heads[:, None] * stride_q_h
    d_all = tl.arange(0, D)

    m = tl.full((HB,), float("-inf"), dtype=tl.float32)
    dsum = tl.zeros((HB,), dtype=tl.float32)
    o_acc = tl.zeros((HB, D), dtype=tl.float32)

    for w0 in range(0, C, BW):
        cols = w0 + tl.arange(0, BW)
        valid = cols < L
        rows = tl.load(indices_ptr + t * stride_idx_t + cols * stride_idx_c,
                       mask=valid, other=0).to(tl.int64)
        s_acc = tl.zeros((HB, BW), dtype=tl.float32)
        for d0 in range(0, D, BD):
            dd = d0 + tl.arange(0, BD)
            q_tile = tl.load(q_base + dd[None, :] * stride_q_d).to(tl.bfloat16)
            k_tile = tl.load(k_ptr + rows[:, None] * stride_kv_t + dd[None, :] * stride_kv_d,
                             mask=valid[:, None], other=0.0).to(tl.bfloat16)
            s_acc += tl.dot(q_tile, tl.trans(k_tile))
        s_acc = tl.where(valid[None, :], s_acc * scale, -1.0e30)

        m_new = tl.maximum(m, tl.max(s_acc, axis=1))
        alpha = tl.exp(m - m_new)
        p = tl.exp(s_acc - m_new[:, None])
        dsum = dsum * alpha + tl.sum(p, axis=1)
        o_acc = o_acc * alpha[:, None]

        v_tile = tl.load(k_ptr + rows[:, None] * stride_kv_t + d_all[None, :] * stride_kv_d,
                         mask=valid[:, None], other=0.0).to(tl.bfloat16)
        o_acc += tl.dot(p.to(tl.bfloat16), v_tile)
        m = m_new

    tl.store(acc_ptr + t * stride_acc_t + heads[:, None] * stride_acc_h
             + d_all[None, :] * stride_acc_d, o_acc)
    st = t * stride_st_t + heads * stride_st_h
    tl.store(max_score_ptr + st, m)
    tl.store(denom_ptr + st, dsum)


def build_causal_band(T, C, dev):
    idx = torch.full((T, C), -1, dtype=torch.int32, device=dev)
    lens = torch.empty((T,), dtype=torch.int32, device=dev)
    for t in range(T):
        s = max(0, t - C + 1)
        n = t + 1 - s
        idx[t, :n] = torch.arange(s, t + 1, dtype=torch.int32, device=dev)
        lens[t] = n
    return idx, lens


def build_strided(T, C, rows, dev):
    """模拟 C=640、gap≈13.5 的那类变体：在整段序列上近似均匀取样，且升序。"""
    idx = torch.full((T, C), -1, dtype=torch.int32, device=dev)
    lens = torch.empty((T,), dtype=torch.int32, device=dev)
    for t in range(T):
        n = min(C, max(1, int((t + 1) * C / T)))
        span = t + 1
        pos = torch.linspace(0, span - 1, n).round().to(torch.int64)
        pos = torch.unique(pos)
        idx[t, :pos.numel()] = pos.to(torch.int32).to(dev)
        lens[t] = pos.numel()
    return idx, lens


def one(T, C, kind="band", HB=4, BW=64, BD=64, stages=1, nw=4, dev="musa:0"):
    H, D = 64, 512
    rows_n = T
    g = torch.Generator().manual_seed(0)
    q = torch.randn(T, H, D, generator=g, dtype=torch.float32).to(torch.bfloat16).to(dev)
    kv = torch.randn(rows_n + 8, D, generator=g, dtype=torch.float32).to(torch.bfloat16).to(dev)
    if kind == "band":
        idx, lens = build_causal_band(T, C, dev)
    else:
        idx, lens = build_strided(T, C, rows_n, dev)
    nv = int((idx >= 0).sum())

    ms = torch.full((T, H), float("-inf"), dtype=torch.float32, device=dev)
    dn = torch.zeros((T, H), dtype=torch.float32, device=dev)
    ac = torch.zeros((T, H, D), dtype=torch.float32, device=dev)
    t0 = time.perf_counter()
    ref(q, kv, idx, lens, 0.11, ms, dn, ac)
    torch.musa.synchronize()
    t_ref = (time.perf_counter() - t0) * 1e3
    ref_out = (ac / dn.clamp_min(1e-30).unsqueeze(-1)).float()

    ms2 = torch.full((T, H), float("-inf"), dtype=torch.float32, device=dev)
    dn2 = torch.zeros((T, H), dtype=torch.float32, device=dev)
    ac2 = torch.zeros((T, H, D), dtype=torch.float32, device=dev)
    grid = (T, triton.cdiv(H, HB))
    args = (H, D, C, 0.11,
            q.stride(0), q.stride(1), q.stride(2),
            kv.stride(0), kv.stride(1),
            idx.stride(0), idx.stride(1),
            ms2.stride(0), ms2.stride(1),
            ac2.stride(0), ac2.stride(1), ac2.stride(2))
    _flash_band_kernel[grid](q, kv, idx, lens, ms2, dn2, ac2, *args,
                             HB=HB, BW=BW, BD=BD, num_warps=nw, num_stages=stages)
    torch.musa.synchronize()
    t0 = time.perf_counter()
    _flash_band_kernel[grid](q, kv, idx, lens, ms2, dn2, ac2, *args,
                             HB=HB, BW=BW, BD=BD, num_warps=nw, num_stages=stages)
    torch.musa.synchronize()
    tf = (time.perf_counter() - t0) * 1e3

    out = (ac2 / dn2.clamp_min(1e-30).unsqueeze(-1)).float()
    diff = (out - ref_out).abs()
    print(f"T={T} C={C:4d} {kind:6s} n_valid={nv:8d} ref={t_ref:8.1f} ms  "
          f"flash={tf:7.1f} ms  {t_ref / tf:5.2f}x  max_abs={diff.max().item():.4g} "
          f"mean_abs={diff.mean().item():.4g}", flush=True)


if __name__ == "__main__":
    import sys as _s
    if len(_s.argv) > 1 and _s.argv[1] == "sweep":
        for hb, bw, nw in ((16, 64, 4), (32, 64, 4), (16, 128, 4), (32, 128, 8), (64, 64, 8)):
            for kind, c in (("strided", 640),):
                try:
                    one(8192, c, kind, HB=hb, BW=bw, BD=64, stages=1, nw=nw)
                except Exception as e:
                    print(f"HB={hb} BW={bw} nw={nw} {kind} C={c} FAIL {type(e).__name__}: {str(e)[:80]}", flush=True)
    else:
        one(8192, 128, "band")
        one(8192, 640, "strided")
