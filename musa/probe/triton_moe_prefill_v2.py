"""最优配置 BM=128 BN=64 BK=32 的数值验证 + 计时（独立脚本）。"""
import time

import torch
import triton
import triton.language as tl


@triton.jit
def _moe_gemm(A, W, S, EXP, C, K: tl.constexpr, N: tl.constexpr,
              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
              W_E, W_N, S_E, S_N):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    e = tl.load(EXP + pid_m)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    j = tl.arange(0, 8)[None, None, :]
    for k0 in range(0, K, BK):
        a = tl.load(A + rows[:, None] * K + k0 + tl.arange(0, BK)[None, :])
        w32 = tl.load(W + e * W_E + cols[:, None] * W_N + (k0 // 8) + tl.arange(0, BK // 8)[None, :])
        byte = (w32[:, :, None] >> (8 * (j // 2))) & 0xFF
        nib = (byte >> (4 * (j % 2))) & 0xF
        m = nib & 7
        sgn = (nib >> 3) & 1
        bits = ((14 + (m >> 1)) << 10) | ((m & 1) << 9)
        bits = tl.where(m >= 2, bits, tl.where(m == 1, 0x3800, 0)) | (sgn << 15)
        sc = tl.load(S + e * S_E + cols[:, None] * S_N + (k0 // 32) + tl.arange(0, BK // 32)[None, :]).to(tl.int32)
        sc3 = tl.reshape(tl.broadcast_to(sc[:, :, None], (BN, BK // 32, 4)), (BN, BK // 8, 1))
        bits = bits + ((sc3 - 127) << 10)
        w = tl.reshape(bits.to(tl.uint16), (BN, BK)).to(tl.float16, bitcast=True)
        acc += tl.dot(a.to(tl.float16), tl.trans(w))
    tl.store(C + rows[:, None] * N + cols[None, :], acc)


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
print(f"validated rel_err={worst:.3e}  (BM={BM} BN={BN} BK={BK})", flush=True)

for _ in range(2):
    _moe_gemm[grid](*args, num_warps=8, num_stages=3)
torch.musa.synchronize()
t0 = time.perf_counter()
R = 20
for _ in range(R):
    _moe_gemm[grid](*args, num_warps=8, num_stages=3)
torch.musa.synchronize()
ms = (time.perf_counter() - t0) / R * 1e3
print(f"{ms:.3f} ms  {2*P*N*K/ms/1e9:.1f} TFLOPS  -> 48 层 {ms*48:.0f} ms", flush=True)
