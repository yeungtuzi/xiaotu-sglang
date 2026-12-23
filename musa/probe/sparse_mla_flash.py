"""J364：给 ds41f 的稀疏 MLA prefill 写一个**分块 + tl.dot** 的版本，对照现有实现在数值与速度上 A/B。

## 为什么要写

上游路径 `accumulate_indexed_sparse_mla_attention_chunk` 用的 kernel
(`_accumulate_indexed_attention_chunk_multihead_kernel`) 是**逐 candidate 标量循环**：

    for candidate_idx in range(0, 512):        # 512 次迭代
        kv = load(indices[t, c])               # 单行 576 个元素
        scores = sum(q * kv)                   # [HEAD_BLOCK] 纯逐元素
        running_acc = running_acc * a + kv * b # [HEAD_BLOCK, 1024] 逐元素 FMA

两个致命点：
1. **没有张量核**：全部是逐元素 fp32 乘加；M=HEAD_BLOCK(=4) 的元素级归约也吃不到 MMA。
2. `running_acc` 是 [4, 1024] fp32 = **16 KB**，跨 512 次迭代必须一直存活 ⇒ 必然 spill 到
   局部内存；每次迭代重写 16 KB ⇒ 每程序 8 MB spill 流量。

实测这一项 3272 ms / 20 层 = 164 ms/层，而按 config 算的下界只有 20–370 ms/整个请求。

## 本文件的做法（标准 flash 结构）

每个程序 = (token, head_block)，把 512 个 candidate 按 BLOCK_N(=64) 分块：
  * 一次 gather 出 [BLOCK_N, BLOCK_D] 的 KV 分块；
  * `tl.dot(q, k^T)` 出 [HEAD_BLOCK, BLOCK_N] 分数（**走 MMA**）；
  * 在线 softmax 更新，累加用 `tl.dot(p, k)`（**走 MMA**）。
迭代次数从 512 降到 8，累加器只在本块内存活，块间在寄存器/smem 里滚。

## 用法

    python3 probe/sparse_mla_flash.py            # 数值对照 + 计时
    python3 probe/sparse_mla_flash.py --big      # 用 T=8192 的真实形状

⚠️ 默认用 bf16 做 dot（fp8 `tl.dot` 在 MUSA 上只有 0.5–3.4 TFLOPS，见
`dev-docs/MUSA_PERF_PITFALLS.md` §1）；数值上与原实现（fp32 逐元素）会有 bf16 量级的差异，
需要单独做质量检查。
"""
import argparse
import os
import sys
import time

import torch
import triton
import triton.language as tl

sys.path.insert(0, "/h/shim")
sys.path.insert(0, "/h/sglang-qsa/python")


@triton.jit
def _flash_indexed_mla_kernel(
    q_ptr, kv_ptr, idx_ptr, lens_ptr,
    max_ptr, den_ptr, acc_ptr,
    stride_q_t: tl.constexpr, stride_q_h: tl.constexpr, stride_q_d: tl.constexpr,
    stride_kv_t, stride_kv_d: tl.constexpr,
    stride_idx_t: tl.constexpr, stride_idx_c: tl.constexpr,
    stride_st_t: tl.constexpr, stride_st_h: tl.constexpr,
    stride_acc_t: tl.constexpr, stride_acc_h: tl.constexpr, stride_acc_d: tl.constexpr,
    num_heads, HEAD_DIM: tl.constexpr, NUM_CAND,
    scale: tl.constexpr,
    HEAD_BLOCK: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_N: tl.constexpr,
):
    t = tl.program_id(0)
    hb = tl.program_id(1)
    hoffs = hb * HEAD_BLOCK + tl.arange(0, HEAD_BLOCK)
    doffs = tl.arange(0, BLOCK_D)
    dmask = doffs < HEAD_DIM
    hmask = hoffs < num_heads

    # 直接以 bf16 载入，避免 fp32 的 q 与 bf16 的副本同时占寄存器/共享内存
    qb = tl.load(q_ptr + t * stride_q_t
                 + hoffs[:, None] * stride_q_h
                 + doffs[None, :] * stride_q_d,
                 mask=hmask[:, None] & dmask[None, :], other=0.0).to(tl.bfloat16)

    m_i = tl.full((HEAD_BLOCK,), float("-inf"), tl.float32)
    l_i = tl.zeros((HEAD_BLOCK,), tl.float32)
    acc = tl.zeros((HEAD_BLOCK, BLOCK_D), tl.float32)

    n_eff = tl.load(lens_ptr + t).to(tl.int32)
    n_eff = tl.minimum(n_eff, NUM_CAND)

    for n0 in range(0, n_eff, BLOCK_N):
        noffs = n0 + tl.arange(0, BLOCK_N)
        nmask = noffs < n_eff
        kidx = tl.load(idx_ptr + t * stride_idx_t + noffs * stride_idx_c,
                       mask=nmask, other=-1)
        vmask = (kidx >= 0) & nmask
        k = tl.load(kv_ptr + kidx.to(tl.int64)[:, None] * stride_kv_t
                    + doffs[None, :] * stride_kv_d,
                    mask=vmask[:, None] & dmask[None, :], other=0.0)
        kb = k.to(tl.bfloat16)
        s = tl.dot(qb, tl.trans(kb)) * scale                       # [HB, BLOCK_N]
        s = tl.where(vmask[None, :], s, -1.0e30)
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        p = tl.exp(s - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        alpha = tl.where(m_new > -1.0e29, alpha, 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), kb)
        m_i = m_new

    tl.store(max_ptr + t * stride_st_t + hoffs * stride_st_h, m_i, mask=hmask)
    tl.store(den_ptr + t * stride_st_t + hoffs * stride_st_h, l_i, mask=hmask)
    tl.store(acc_ptr + t * stride_acc_t + hoffs[:, None] * stride_acc_h
             + doffs[None, :] * stride_acc_d,
             acc, mask=hmask[:, None] & dmask[None, :])


def flash_accumulate(q, kv_flat, indices, lens, scale, max_score, denom, acc,
                     head_block=16, block_n=64, stages=1, warps=4):
    T, H, D = q.shape
    block_d = triton.next_power_of_2(D)
    grid = (T, triton.cdiv(H, head_block))
    _flash_indexed_mla_kernel[grid](
        q, kv_flat, indices, lens, max_score, denom, acc,
        q.stride(0), q.stride(1), q.stride(2),
        kv_flat.stride(0), kv_flat.stride(1),
        indices.stride(0), indices.stride(1),
        max_score.stride(0), max_score.stride(1),
        acc.stride(0), acc.stride(1), acc.stride(2),
        H, D, indices.shape[1], float(scale),
        HEAD_BLOCK=head_block, BLOCK_D=block_d, BLOCK_N=block_n,
        num_warps=warps, num_stages=stages,
    )


def reference(q, kv_flat, indices, lens, scale, max_score, denom, acc):
    from vllm.v1.attention.backends.mla.sparse_mla_kernels import (
        accumulate_indexed_sparse_mla_attention_chunk as _ref,
    )
    _ref(q, kv_flat, indices, lens, float(scale), max_score, denom, acc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--big", action="store_true")
    ap.add_argument("--head-block", type=int, default=16)
    ap.add_argument("--block-n", type=int, default=16)
    ap.add_argument("--stages", type=int, default=1)
    ap.add_argument("--warps", type=int, default=4)
    ap.add_argument("--skip-ref", action="store_true")
    args = ap.parse_args()

    dev = "musa:0"
    T = 8192 if args.big else 512
    H, D = 64, 576
    C = 512          # index_topk
    ROWS = 200000

    g = torch.Generator().manual_seed(0)
    q = torch.randn(T, H, D, generator=g, dtype=torch.float32).to(torch.bfloat16).to(dev)
    kv = torch.randn(ROWS, D, generator=g, dtype=torch.float32).to(torch.bfloat16).to(dev)
    lens = torch.full((T,), C, dtype=torch.int32, device=dev)
    idx = torch.randint(0, ROWS, (T, C), generator=g).to(torch.int32).to(dev)
    scale = 0.11

    def bufs():
        return (torch.full((T, H), float("-inf"), dtype=torch.float32, device=dev),
                torch.zeros((T, H), dtype=torch.float32, device=dev),
                torch.zeros((T, H, D), dtype=torch.float32, device=dev))

    def run_new(m, d, a):
        flash_accumulate(q, kv, idx, lens, scale, m, d, a,
                         head_block=args.head_block, block_n=args.block_n,
                         stages=args.stages, warps=args.warps)

    m2, d2, a2 = bufs()
    try:
        run_new(m2, d2, a2)
        torch.musa.synchronize()
    except Exception as e:
        print(f"[FAIL] hb={args.head_block} bn={args.block_n} st={args.stages} "
              f"wp={args.warps}: {type(e).__name__}: {str(e)[:80]}", flush=True)
        return

    if not args.skip_ref:
        m1, d1, a1 = bufs()
        reference(q, kv, idx, lens, scale, m1, d1, a1)
        torch.musa.synchronize()
        for name, x, y in (("max", m1, m2), ("denom", d1, d2), ("acc", a1, a2)):
            diff = (x.float() - y.float()).abs()
            rel = (diff / y.float().abs().clamp_min(1e-6)).max().item()
            print(f"  {name:6s} max_abs={diff.max().item():.5g}  max_rel={rel:.4g}", flush=True)

    def bench(fn, name, iters=5):
        for _ in range(2):
            fn()
        torch.musa.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.musa.synchronize()
        dt = (time.perf_counter() - t0) / iters * 1e3
        print(f"  {name:18s} {dt:9.2f} ms/次", flush=True)
        return dt

    m1, d1, a1 = bufs()
    t_ref = 0.0
    if not args.skip_ref:
        t_ref = bench(lambda: reference(q, kv, idx, lens, scale, m1, d1, a1), "reference")
    t_new = bench(lambda: run_new(m1, d1, a1), "flash")
    tag = f"T={T} hb={args.head_block} bn={args.block_n} st={args.stages} wp={args.warps}"
    if t_ref:
        print(f"RESULT {tag} ref={t_ref:.1f}ms new={t_new:.1f}ms speedup={t_ref / t_new:.2f}x",
              flush=True)
    else:
        print(f"RESULT {tag} new={t_new:.1f}ms", flush=True)


if __name__ == "__main__":
    main()
