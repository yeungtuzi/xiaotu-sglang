"""J402：把"稀疏 MLA"按**带状滑窗**重写（方向 2 的核心）。

事实（J401 实测）：prefill 时每个 token 的候选是**连续 128 行**，且 n_valid 精确等于
sum(min(128, t+1)) ⇒ token t 看 KV 的因果窗 [t-127, t]（开头截断）。

于是不需要 gather：直接按 flash attention 的两段 tl.dot 写：

    S = Q[HB,512] @ K_win[128,512]^T      (逐 d 块累加)
    P = softmax(S*scale)  (causal 掩码)
    acc = P[HB,128] @ V_win[128,512]      (逐 dv 块)

形状 (HB=16, K=512, N=128) / (M=16, K=128, N=128) 都能吃张量核。
本脚本：与现役 reference kernel 做**数值比对** + 计时。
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
    q_ptr, k_ptr, out_ptr,
    T, H: tl.constexpr, D: tl.constexpr, WIN: tl.constexpr,
    scale,
    HB: tl.constexpr, BD: tl.constexpr, DV: tl.constexpr,
):
    t = tl.program_id(0)
    hb = tl.program_id(1)
    heads = hb * HB + tl.arange(0, HB)

    start = tl.maximum(0, t - WIN + 1)
    L = t + 1 - start
    rows = start + tl.arange(0, WIN)            # 窗口内每行在 KV 里的位置
    row_ok = tl.arange(0, WIN) < L              # 超出因果长度的要 mask

    # ── S = Q @ K^T，按 d 分块累加
    s_acc = tl.zeros((HB, WIN), dtype=tl.float32)
    for d0 in range(0, D, BD):
        dd = d0 + tl.arange(0, BD)
        q_tile = tl.load(q_ptr + t * H * D + heads[:, None] * D + dd[None, :]).to(tl.bfloat16)
        k_tile = tl.load(k_ptr + rows[:, None] * D + dd[None, :],
                         mask=row_ok[:, None], other=0.0).to(tl.bfloat16)
        s_acc += tl.dot(q_tile, tl.trans(k_tile))
    s_acc = s_acc * scale
    s_acc = tl.where(row_ok[None, :], s_acc, -1.0e30)

    m = tl.max(s_acc, axis=1)
    p = tl.exp(s_acc - m[:, None])
    denom = tl.sum(p, axis=1)
    p = p / denom[:, None]                      # [HB, WIN]

    # ── acc = P @ V，按 dv 分块
    for dv0 in range(0, D, DV):
        dvv = dv0 + tl.arange(0, DV)
        v_tile = tl.load(k_ptr + rows[:, None] * D + dvv[None, :],
                         mask=row_ok[:, None], other=0.0).to(tl.bfloat16)
        o = tl.dot(p.to(tl.bfloat16), v_tile)   # [HB, DV]
        tl.store(out_ptr + t * H * D + heads[:, None] * D + dvv[None, :], o.to(tl.bfloat16))


def build_causal_band(T, WIN, device):
    """按 J401 的实测结构造 indices/lens：token t 看 [max(0,t-WIN+1), t]。"""
    idx = torch.full((T, WIN), -1, dtype=torch.int32, device=device)
    lens = torch.empty((T,), dtype=torch.int32, device=device)
    for t in range(T):
        s = max(0, t - WIN + 1)
        n = t + 1 - s
        idx[t, :n] = torch.arange(s, t + 1, dtype=torch.int32, device=device)
        lens[t] = n
    return idx, lens


def main():
    dev = "musa:0"
    T, H, D, WIN = 8192, 64, 512, 128
    g = torch.Generator().manual_seed(0)
    q = torch.randn(T, H, D, generator=g, dtype=torch.float32).to(torch.bfloat16).to(dev)
    kv = torch.randn(T, D, generator=g, dtype=torch.float32).to(torch.bfloat16).to(dev)
    idx, lens = build_causal_band(T, WIN, dev)
    print(f"n_valid={int((idx>=0).sum())} (期望 {sum(min(WIN,t+1) for t in range(T))})", flush=True)

    # ── reference
    ms = torch.full((T, H), float("-inf"), dtype=torch.float32, device=dev)
    dn = torch.zeros((T, H), dtype=torch.float32, device=dev)
    ac = torch.zeros((T, H, D), dtype=torch.float32, device=dev)
    t0 = time.perf_counter()
    ref(q, kv, idx, lens, 0.11, ms, dn, ac)
    torch.musa.synchronize()
    t_ref = (time.perf_counter() - t0) * 1e3
    ref_out = (ac / dn.clamp_min(1e-30).unsqueeze(-1)).to(torch.bfloat16)

    # ── banded
    out = torch.zeros((T, H, D), dtype=torch.bfloat16, device=dev)
    HB, BD, DV = 16, 64, 128
    grid = (T, triton.cdiv(H, HB))
    _banded_mla_kernel[grid](q, kv, out, T, H, D, WIN, 0.11, HB, BD, DV,
                             num_warps=4, num_stages=2)
    torch.musa.synchronize()
    t0 = time.perf_counter()
    _banded_mla_kernel[grid](q, kv, out, T, H, D, WIN, 0.11, HB, BD, DV,
                             num_warps=4, num_stages=2)
    torch.musa.synchronize()
    t_band = (time.perf_counter() - t0) * 1e3

    d = (out.float() - ref_out.float()).abs()
    print(f"ref   {t_ref:7.1f} ms", flush=True)
    print(f"band  {t_band:7.1f} ms   speedup={t_ref / t_band:.2f}x", flush=True)
    print(f"数值 max_abs={d.max().item():.5g}  mean_abs={d.mean().item():.5g}  "
          f"rel={(d / ref_out.float().abs().clamp_min(1e-3)).max().item():.4g}", flush=True)


if __name__ == "__main__":
    main()
