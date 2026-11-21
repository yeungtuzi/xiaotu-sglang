#!/usr/bin/env python3
"""带路由 gather 的 fp8 GEMM 独立校验脚本（MoE fp8 集成的最后一关）。

模拟真实 MoE 的排布：`moe_align_block_size` 产出的 `sorted_token_ids`（按 expert
分块、块内是 token*topk 槽位号、padded 槽位取 sentinel=P）与 `expert_ids`。
kernel 用 `expert_ids[by]` 选权重行区间、用 `sorted_token_ids[by*BM+i]` gather A 行。

用法：MUSA_VISIBLE_DEVICES=1 python3 moe_fp8_gather_gemm.py --dev 0
"""
import argparse
import time

import torch


def ref_gemm(A8, W8, col_scale, sorted_ids, expert_ids, P, N, E, BM):
    """逐块参考实现（fp32 计算）。"""
    out = torch.zeros((P, N), dtype=torch.float32, device=A8.device)
    nb = expert_ids.numel()
    for b in range(nb):
        e = int(expert_ids[b])
        rows = sorted_ids[b * BM : (b + 1) * BM].to(torch.int64)
        keep = rows < P
        if not bool(keep.any()):
            continue
        idx = rows[keep]
        # fp8 的 MUSA 索引算子未实现，先转 bf16 再 gather
        a = A8.to(torch.bfloat16)[idx].float()
        w = W8.to(torch.bfloat16)[e * N : (e + 1) * N].float()
        out[idx] += (a @ w.T) * col_scale[e * N : (e + 1) * N].unsqueeze(0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--E", type=int, default=512)
    ap.add_argument("--N", type=int, default=1280)
    ap.add_argument("--K", type=int, default=2560)
    ap.add_argument("--BM", type=int, default=128)
    ap.add_argument("--dev", type=int, default=0)
    a = ap.parse_args()
    torch.musa.set_device(a.dev)

    import tilelang
    import tilelang.language as T

    P = a.tokens * a.topk
    E, N, K, BM = a.E, a.N, a.K, a.BM

    torch.manual_seed(0)
    A8 = (torch.randn(P, K, device="musa") * 0.05).to(torch.float8_e4m3fn)
    W8 = (torch.randn(E * N, K, device="musa") * 0.05).to(torch.float8_e4m3fn)
    col = torch.rand(E * N, device="musa") * 0.5 + 0.75

    # 合成路由：每个槽位随机选一个 expert（模拟真实 topk 分布）
    slot_expert = torch.randint(0, E, (P,), device="musa", dtype=torch.int32)
    order = torch.argsort(slot_expert, stable=True)
    sorted_ids = order.to(torch.int32)
    # 每 BM 个一块，块内必须同一个 expert（排序后天然满足，最后一块可能跨界 -> 用 sentinel 补齐切分）
    nb = (P + BM - 1) // BM
    expert_ids = torch.empty(nb, dtype=torch.int32, device="musa")
    pad = nb * BM - P
    if pad:
        sorted_ids = torch.cat(
            [sorted_ids, torch.full((pad,), P, dtype=torch.int32, device="musa")]
        )
    for b in range(nb):
        row0 = b * BM
        e0 = int(slot_expert[sorted_ids[row0]] ) if int(sorted_ids[row0]) < P else 0
        expert_ids[b] = e0
    # 参考实现按块内"第一个行的 expert"取值（与 kernel 一致）
    ref = ref_gemm(A8, W8, col, sorted_ids, expert_ids, P, N, E, BM)

    @tilelang.jit(
        pass_configs={
            tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        }
    )
    def build(P, N, K, E, BM, BN, BK, stages, threads):
        PB = (P + BM - 1) // BM

        @T.prim_func
        def main(
            A8: T.Tensor((P, K), "float8_e4m3fn"),
            W8: T.Tensor((E * N, K), "float8_e4m3fn"),
            Col: T.Tensor((E * N,), "float32"),
            RowSrc: T.Tensor((PB * BM,), "int32"),
            BlockExpert: T.Tensor((PB,), "int32"),
            Cout: T.Tensor((P, N), "float32"),
        ):
            with T.Kernel(T.ceildiv(N, BN), PB, threads=threads) as (bx, by):
                As = T.alloc_shared((BM, BK), "float8_e4m3fn")
                Bs = T.alloc_shared((BN, BK), "float8_e4m3fn")
                Rows = T.alloc_shared((BM,), "int32")
                Cs = T.alloc_shared((BN,), "float32")
                Cl = T.alloc_fragment((BM, BN), "float32")
                T.clear(Cl)
                T.copy(RowSrc[by * BM], Rows)
                e = BlockExpert[by]
                for n in T.Parallel(BN):
                    Cs[n] = Col[e * N + bx * BN + n]
                for k in T.Pipelined(T.ceildiv(K, BK), num_stages=stages):
                    for i, kk in T.Parallel(BM, BK):
                        r = T.min(Rows[i], P - 1)
                        v = A8[r, k * BK + kk]
                        As[i, kk] = T.if_then_else(
                            Rows[i] < P, v, T.Cast("float8_e4m3fn", T.float32(0.0))
                        )
                    T.copy(W8[e * N + bx * BN, k * BK], Bs)
                    T.gemm(As, Bs, Cl, transpose_B=True)
                for i, j in T.Parallel(BM, BN):
                    r = T.min(Rows[i], P - 1)
                    v = Cl[i, j] * Cs[j] * T.if_then_else(
                        Rows[i] < P, T.float32(1.0), T.float32(0.0)
                    )
                    Cout[r, bx * BN + j] = v

        return main

    for BMk, BN, BK, st, th in ((BM, 256, 128, 3, 256), (BM, 128, 128, 3, 256)):
        try:
            kern = build(P, N, K, E, BMk, BN, BK, st, th)
            out = torch.zeros((P, N), dtype=torch.float32, device="musa")
            kern(A8, W8, col, sorted_ids, expert_ids, out)
            torch.musa.synchronize()
            err = (out - ref).abs().max().item()
            rel = err / ref.abs().max().item()
            t0 = time.perf_counter()
            for _ in range(5):
                kern(A8, W8, col, sorted_ids, expert_ids, out)
            torch.musa.synchronize()
            ms = (time.perf_counter() - t0) / 5 * 1e3
            tf = 2 * P * N * K / ms / 1e9
            print(f"  BM{BMk}/BN{BN}/BK{BK}: {ms:7.2f} ms {tf:6.1f} TFLOPS  "
                  f"max_err={err:.3e} rel={rel:.3e}")
        except Exception as ex:
            print(f"  BM{BMk}/BN{BN}/BK{BK}: FAIL {type(ex).__name__}: {str(ex)[:160]}")


if __name__ == "__main__":
    main()
