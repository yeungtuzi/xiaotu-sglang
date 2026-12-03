#!/usr/bin/env python3
"""Measure actual Triton gu_direct + down_direct + split latency on GPU2 (with float32 out and uint8 e8m0 scales)."""
import sys
import time
import torch
import triton

sys.path.insert(0, "/h/sglang-qsa/python")
import sglang.srt.layers.moe.hot_expert_pool as hep


def wall_best(fn, iters=15):
    for _ in range(3):
        fn()
    torch.musa.synchronize()
    best = 1e9
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.musa.synchronize()
        best = min(best, time.perf_counter() - t0)
    return best


def main():
    torch.musa.set_device(0)
    dev = torch.device("musa", 0)
    H, I, S, K = 5120, 2304, 64, 6
    w13 = torch.randint(-60, 60, (S, 2 * I, H), dtype=torch.int8, device=dev).to(torch.float8_e4m3fn)
    s13 = torch.full((S, 2 * I, H // 32), 120, dtype=torch.uint8, device=dev)
    w2 = torch.randint(-60, 60, (S, H, I), dtype=torch.int8, device=dev).to(torch.float8_e4m3fn)
    s2 = torch.full((S, H, I // 32), 120, dtype=torch.uint8, device=dev)

    print("=== Full Triton direct 100%-hit (gu_direct + down_direct + out_f32) vs T=1, 4, 6 ===", flush=True)
    for T_test in (1, 4, 6):
        P = T_test * K
        BN, BK, NG_K = hep._pick_direct_tile(P)
        xt = torch.randn((T_test, H), dtype=torch.bfloat16, device=dev)
        slots_t = torch.arange(P, device=dev, dtype=torch.int32)
        wts_t = torch.ones((P,), dtype=torch.float32, device=dev) / K
        act_t = torch.empty((P, I), dtype=torch.bfloat16, device=dev)
        out_t = torch.empty((T_test, H), dtype=torch.float32, device=dev)

        def run_gu():
            hep._fp8_blk32_gu_direct_kernel[(P, triton.cdiv(I, BN))](
                xt, w13, s13, slots_t, act_t, H, I, K, 10.0, BN, BK, NG_K, num_warps=4
            )

        def run_down():
            out_t.zero_()
            hep._fp8_blk32_down_direct_kernel[(P, triton.cdiv(H, BN))](
                act_t, w2, s2, slots_t, wts_t, out_t, H, I, K, BN, BK, NG_K, num_warps=4
            )

        def run_both():
            run_gu()
            run_down()

        tg = wall_best(run_gu)
        td = wall_best(run_down)
        tb = wall_best(run_both)
        print(f"  T={T_test} (P={P}, BN={BN}, BK={BK}): gu={tg*1e3:.3f}ms down={td*1e3:.3f}ms TOTAL={tb*1e3:.3f}ms/layer (40L={tb*40*1e3:.1f}ms)", flush=True)

    # Zero-hit early-exit cost
    P = 6
    BN, BK, NG_K = hep._pick_direct_tile(P)
    xt = torch.randn((1, H), dtype=torch.bfloat16, device=dev)
    slots_neg = torch.full((P,), -1, device=dev, dtype=torch.int32)
    wts_t = torch.zeros((P,), dtype=torch.float32, device=dev)
    act_t = torch.empty((P, I), dtype=torch.bfloat16, device=dev)
    out_t = torch.empty((1, H), dtype=torch.float32, device=dev)
    def run_zero():
        out_t.zero_()
        hep._fp8_blk32_gu_direct_kernel[(P, triton.cdiv(I, BN))](
            xt, w13, s13, slots_neg, act_t, H, I, K, 10.0, BN, BK, NG_K, num_warps=4
        )
        hep._fp8_blk32_down_direct_kernel[(P, triton.cdiv(H, BN))](
            act_t, w2, s2, slots_neg, wts_t, out_t, H, I, K, BN, BK, NG_K, num_warps=4
        )
    tz = wall_best(run_zero)
    print(f"  Zero-hit early-exit overhead (T=1, P=6): {tz*1e6:.1f}us/layer (40L={tz*40*1e3:.2f}ms)", flush=True)


if __name__ == "__main__":
    main()
