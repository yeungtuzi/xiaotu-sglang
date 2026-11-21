"""验证最优配置 BM=128 BN=64 BK=32 的数值正确性（干净版）。"""
import time

import torch
import triton
import triton.language as tl

exec(open("/home/mccuseradmin/s5000/probe/triton_moe_prefill.py").read().split("def main()")[0])


def run():
    dev = "musa"
    E, N, K = 512, 1280, 2560
    P = 9216
    BM, BN, BK = 128, 64, 32
    Wb = torch.randint(0, 256, (E, N, K // 2), device=dev, dtype=torch.uint8)
    W32 = Wb.view(torch.int32)
    S = torch.full((E, N, K // 32), 127, device=dev, dtype=torch.uint8)
    A = (torch.randn(P, K, device=dev) * 0.1).to(torch.float16)
    EXP = (torch.arange(P // BM, device=dev, dtype=torch.int32) % E).contiguous()
    C = torch.zeros(P, N, device=dev, dtype=torch.float32)
    grid = (P // BM, N // BN)
    args = (A, W32, S, EXP, C, K, N, BM, BN, BK,
            W32.stride(0), W32.stride(1), S.stride(0), S.stride(1))
    _moe_gemm[grid](*args, num_warps=8, num_stages=3)
    torch.musa.synchronize()

    e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                         -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], device=dev)
    worst = 0.0
    for blk in range(6):
        e = int(EXP[blk])
        lo = e2m1[(Wb[e] & 0xF).long()]
        hi = e2m1[((Wb[e] >> 4) & 0xF).long()]
        wd = torch.stack((lo, hi), -1).reshape(N, K).float()
        ref = A[blk * BM:(blk + 1) * BM].float() @ wd.T
        got = C[blk * BM:(blk + 1) * BM].float()
        worst = max(worst, float((got - ref).abs().max() / ref.abs().max()))
    print(f"validated rel_err={worst:.3e} (BM={BM} BN={BN} BK={BK})", flush=True)

    for _ in range(2):
        _moe_gemm[grid](*args, num_warps=8, num_stages=3)
    torch.musa.synchronize()
    t0 = time.perf_counter()
    R = 20
    for _ in range(R):
        _moe_gemm[grid](*args, num_warps=8, num_stages=3)
    torch.musa.synchronize()
    ms = (time.perf_counter() - t0) / R * 1e3
    print(f"{ms:.3f} ms  {2*P*N*K/ms/1e9:.1f} TFLOPS  -> 48层 {ms*48:.0f} ms", flush=True)


run()
