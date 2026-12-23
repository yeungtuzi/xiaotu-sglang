"""J406：带状 MLA 的可用版 —— **窗口分块 + online softmax**。

上一版一次性把整个窗口装进 tl.dot，当 C=512 时共享内存需求 565 KB > 192 KB 上限而崩。
这版按 BW=128 分块做标准 flash 流程：

    for w0 in range(0, WIN, BW):
        S = Q[HB,D] @ K_blk[BW,D]^T        (d 分块累加)
        m_new = max(m, rowmax(S)); rescale(acc, d) by exp(m-m_new)
        P = exp(S - m_new); d += rowsum(P)
        acc += P[HB,BW] @ V_blk[BW,D]      (dv 分块)

共享内存只与 BW 有关，与 C 无关。本脚本对 C=128 与 C=512 两种形状都做数值比对 + 计时。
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
def _banded_mla_kernel(
    q_ptr, k_ptr, indices_ptr, lens_ptr,
    max_score_ptr, denom_ptr, acc_ptr,
    H: tl.constexpr, D: tl.constexpr, WIN: tl.constexpr,
    scale,
    stride_q_t, stride_q_h, stride_q_d: tl.constexpr,
    stride_kv_t, stride_kv_d: tl.constexpr,
    stride_idx_t, stride_idx_c: tl.constexpr,
    stride_st_t, stride_st_h: tl.constexpr,
    stride_acc_t, stride_acc_h, stride_acc_d: tl.constexpr,
    HB: tl.constexpr, BW: tl.constexpr, BD: tl.constexpr, DV: tl.constexpr,
):
    t = tl.program_id(0)
    hb = tl.program_id(1)
    heads = hb * HB + tl.arange(0, HB)
    start = tl.load(indices_ptr + t * stride_idx_t).to(tl.int64)
    L = tl.load(lens_ptr + t).to(tl.int32)

    q_base = q_ptr + t * stride_q_t + heads[:, None] * stride_q_h
    acc_base = acc_ptr + t * stride_acc_t + heads[:, None] * stride_acc_h

    m = tl.full((HB,), float("-inf"), dtype=tl.float32)
    dsum = tl.zeros((HB,), dtype=tl.float32)
    o_acc = tl.zeros((HB, DV), dtype=tl.float32)

    for w0 in range(0, WIN, BW):
        offs = w0 + tl.arange(0, BW)
        valid = offs < L
        rows = start + offs.to(tl.int64)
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

        for dv0 in range(0, DV):
            dvv = dv0 + tl.arange(0, DV)
            v_tile = tl.load(k_ptr + rows[:, None] * stride_kv_t + dvv[None, :] * stride_kv_d,
                             mask=valid[:, None], other=0.0).to(tl.bfloat16)
            o_acc += tl.dot(p.to(tl.bfloat16), v_tile)
        m = m_new

    for dv0 in range(0, D, DV):
        dvv = dv0 + tl.arange(0, DV)
        tl.store(acc_base + dvv[None, :] * stride_acc_d, o_acc)
    st = t * stride_st_t + heads * stride_st_h
    tl.store(max_score_ptr + st, m)
    tl.store(denom_ptr + st, dsum)


def build_band(T, WIN, dev):
    idx = torch.full((T, WIN), -1, dtype=torch.int32, device=dev)
    lens = torch.empty((T,), dtype=torch.int32, device=dev)
    for t in range(T):
        s = max(0, t - WIN + 1)
        n = t + 1 - s
        idx[t, :n] = torch.arange(s, t + 1, dtype=torch.int32, device=dev)
        lens[t] = n
    return idx, lens


def one(T, WIN, HB=16, BW=128, BD=64, DV=128, stages=2, dev="musa:0"):
    H, D = 64, 512
    g = torch.Generator().manual_seed(0)
    q = torch.randn(T, H, D, generator=g, dtype=torch.float32).to(torch.bfloat16).to(dev)
    kv = torch.randn(T, D, generator=g, dtype=torch.float32).to(torch.bfloat16).to(dev)
    idx, lens = build_band(T, WIN, dev)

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
    args = (H, D, WIN, 0.11,
            q.stride(0), q.stride(1), q.stride(2),
            kv.stride(0), kv.stride(1),
            idx.stride(0), idx.stride(1),
            ms2.stride(0), ms2.stride(1),
            ac2.stride(0), ac2.stride(1), ac2.stride(2))
    _banded_mla_kernel[grid](q, kv, idx, lens, ms2, dn2, ac2, *args,
                             HB=HB, BW=BW, BD=BD, DV=DV, num_warps=4, num_stages=stages)
    torch.musa.synchronize()
    _banded_mla_kernel[grid](q, kv, idx, lens, ms2, dn2, ac2, *args,
                             HB=HB, BW=BW, BD=BD, DV=DV, num_warps=4, num_stages=stages)
    torch.musa.synchronize()
    t_band = (time.perf_counter() - t0) * 1e3

    out = (ac2 / dn2.clamp_min(1e-30).unsqueeze(-1)).float()
    diff = (out - ref_out).abs()
    print(f"T={T} WIN={WIN:4d} ref={t_ref:7.1f} ms  band={t_band:6.1f} ms  "
          f"speedup={t_ref / t_band:5.2f}x  max_abs={diff.max().item():.5g} "
          f"mean_abs={diff.mean().item():.5g}", flush=True)


def sweep():
    """J406：先找一组能装进 192 KB 共享内存的 (HB,BW,BD,DV,stages)。"""
    import itertools
    for HB, BW, BD, DV, st in itertools.product((16, 8), (64,), (32, 64), (64,), (1, 2)):
        try:
            one(2048, 128, HB=HB, BW=BW, BD=BD, DV=DV, stages=st)
        except Exception as e:
            print(f"HB={HB} BW={BW} BD={BD} DV={DV} st={st}  FAIL {type(e).__name__}: "
                  f"{str(e)[:90]}", flush=True)


if __name__ == "__main__":
    import sys as _s
    if len(_s.argv) > 1 and _s.argv[1] == "sweep":
        sweep()
    else:
        one(2048, 128, HB=16, BW=64, BD=32, DV=64, stages=1)
        one(2048, 512, HB=16, BW=64, BD=32, DV=64, stages=1)
        one(8192, 128, HB=16, BW=64, BD=32, DV=64, stages=1)
        one(8192, 512, HB=16, BW=64, BD=32, DV=64, stages=1)
