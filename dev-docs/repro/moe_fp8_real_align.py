#!/usr/bin/env python3
"""用**真实** moe_align_block_size 输出 + identity-row kernel 做端到端数值校验。

复现模型内的条件：P = tokens*topk（40960）、E=512、BM=128，
`expert_ids` 里可能有 -1（filtered/空 expert），`sorted_ids` 尾部是 max 容量的哨兵。

用法：MUSA_VISIBLE_DEVICES=1 python3 moe_fp8_real_align.py --dev 0
"""
import argparse
import time

import torch


def ref_from_sorted(A, W, col, sorted_ids, expert_ids, P, N, BM):
    out = torch.zeros((P, N), dtype=torch.float32, device=A.device)
    nb = expert_ids.numel()
    for b in range(nb):
        e = int(expert_ids[b])
        rows = sorted_ids[b * BM : (b + 1) * BM].to(torch.int64)
        keep = rows < P
        if not bool(keep.any()):
            continue
        idx = rows[keep]
        a = A.to(torch.bfloat16).index_select(0, idx).float()
        w = W.to(torch.bfloat16)[e * N : (e + 1) * N].float() if e >= 0 else None
        if w is None:
            continue
        out.index_add_(0, idx, (a @ w.T) * col[e * N : (e + 1) * N].unsqueeze(0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--E", type=int, default=512)
    ap.add_argument("--N", type=int, default=1280)
    ap.add_argument("--K", type=int, default=2560)
    ap.add_argument("--dev", type=int, default=0)
    a = ap.parse_args()
    torch.musa.set_device(a.dev)
    from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
        moe_align_block_size,
    )

    P = a.tokens * a.topk
    E, N, K, BM = a.E, a.N, a.K, 128
    torch.manual_seed(0)
    topk_ids = torch.randint(0, E, (a.tokens, a.topk), dtype=torch.int32, device="musa")
    sorted_ids, expert_ids, num_post = moe_align_block_size(topk_ids, BM, E)
    num_post = int(num_post.item())
    npb = (num_post + BM - 1) // BM
    print(f"check: P={P} num_post={num_post} npb={npb} sorted_len={sorted_ids.numel()} "
          f"expert_len={expert_ids.numel()} neg_experts={(expert_ids[:npb] < 0).sum().item()}")

    need = npb * BM
    P_pad = need
    print(f"P_pad={P_pad} (=npb*BM)")
    A = (torch.randn(P_pad, K, device="musa") * 0.05).to(torch.float8_e4m3fn)
    W = (torch.randn(E * N, K, device="musa") * 0.05).to(torch.float8_e4m3fn)
    col = torch.rand(E * N, device="musa") * 0.5 + 0.75

    sids = sorted_ids[:need].clone()
    if sids.numel() < need:
        sids = torch.cat([sids, torch.full((need - sids.numel(),), P, dtype=torch.int32, device="musa")])
    eids = expert_ids[:npb].clone()
    ref = ref_from_sorted(A, W, col, sids, eids, P, N, BM)   # 只看前 P 行

    import tilelang
    import tilelang.language as T

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        }
    )
    def build(P, N, K, E, BM, BN, BK, stages, threads):
        PB = (P + BM - 1) // BM  # P 这里传的就是 P_pad

        @T.prim_func
        def main(
            A8: T.Tensor((P, K), "float8_e4m3fn"),
            W8: T.Tensor((E * N, K), "float8_e4m3fn"),
            Col: T.Tensor((E * N,), "float32"),
            BlockExpert: T.Tensor((PB,), "int32"),
            Cout: T.Tensor((P, N), "bfloat16"),
        ):
            with T.Kernel(T.ceildiv(N, BN), PB, threads=threads) as (bx, by):
                As = T.alloc_shared((BM, BK), "float8_e4m3fn")
                Bs = T.alloc_shared((BN, BK), "float8_e4m3fn")
                Cs = T.alloc_shared((BN,), "float32")
                Cl = T.alloc_fragment((BM, BN), "float32")
                T.clear(Cl)
                e = T.max(BlockExpert[by], 0)
                for n in T.Parallel(BN):
                    Cs[n] = Col[e * N + bx * BN + n]
                for k in T.Pipelined(T.ceildiv(K, BK), num_stages=stages):
                    T.copy(A8[by * BM, k * BK], As)
                    T.copy(W8[e * N + bx * BN, k * BK], Bs)
                    T.gemm(As, Bs, Cl, transpose_B=True)
                for i, j in T.Parallel(BM, BN):
                    Cl[i, j] = Cl[i, j] * Cs[j]
                T.copy(Cl, Cout[by * BM, bx * BN])

        return main

    kern = build(P_pad, N, K, E, BM, 256, 128, 3, 256)
    out = torch.zeros((P_pad, N), dtype=torch.bfloat16, device="musa")
    kern(A, W, col, eids, out)
    torch.musa.synchronize()
    # kernel 输出是 **sorted 顺序**：第 r 行对应槽位 sids[r]；
    # 参考实现写的是槽位顺序 ⇒ 把参考按 sorted 顺序取出来比对。
    keep = sids < P                       # [P_pad] 真实槽位掩码
    got = out.float()[keep]               # kernel 的第 r 行 -> 槽位 sids[r]
    exp = ref.index_select(0, sids[keep].to(torch.int64))
    err = (got - exp).abs().max().item()
    rel = err / exp.abs().max().item()
    t0 = time.perf_counter()
    for _ in range(5):
        kern(A, W, col, eids, out)
    torch.musa.synchronize()
    ms = (time.perf_counter() - t0) / 5 * 1e3
    print(f"  块级 identity kernel: {ms:7.2f} ms  2PNK/ms={2*P*N*K/ms/1e9:6.1f} TFLOPS (P_pad={P_pad})  "
          f"max_err={err:.3e} rel={rel:.3e}")


if __name__ == "__main__":
    main()
