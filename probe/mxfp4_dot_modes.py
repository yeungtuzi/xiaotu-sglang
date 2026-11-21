"""对照：同一 LUT 反量化逻辑，dot 分别用 bf16 / fp8，看 MUSA Triton 是否支持 FP8 dot。"""
import os

import torch
import torchada  # noqa: F401
import triton
import triton.language as tl

E2M1_LUT = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


@triton.jit
def gemm(A, Bq, C, M, N, K, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
         BLOCK_K: tl.constexpr, USE_FP8: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        a = tl.load(A + offs_m[:, None] * K + offs_k[None, :])
        b_bytes = tl.load(Bq + offs_n[:, None] * (K // 2) + (offs_k[None, :] // 2)).to(tl.int32)
        nib = tl.where(offs_k[None, :] % 2 == 0, b_bytes & 0x0F, (b_bytes >> 4) & 0x0F)
        sign = (nib >> 3) & 1
        ab = nib & 0x07
        table = tl.where(ab == 0, 0.0,
                tl.where(ab == 1, 0.5,
                tl.where(ab == 2, 1.0,
                tl.where(ab == 3, 1.5,
                tl.where(ab == 4, 2.0,
                tl.where(ab == 5, 3.0,
                tl.where(ab == 6, 4.0, 6.0)))))))
        val = tl.where(sign == 1, -table, table)
        if USE_FP8:
            a_c = a.to(tl.float8e4nv)
            b_c = val.to(tl.float8e4nv)
        else:
            a_c = a
            b_c = val.to(tl.bfloat16)
        acc += tl.dot(a_c, tl.trans(b_c))
    tl.store(C + offs_m[:, None] * N + offs_n[None, :], acc)


def ref(A, Bq):
    n, k2 = Bq.shape
    k = k2 * 2
    b = Bq.to(torch.int32)
    lo = (b & 0x0F).to(torch.int64)
    hi = ((b >> 4) & 0x0F).to(torch.int64)
    nib = torch.stack([lo, hi], dim=-1).reshape(n, k)
    lut = torch.tensor(E2M1_LUT, dtype=torch.float32, device=Bq.device)
    return A.float() @ lut[nib].t()


def run(use_fp8: bool):
    torch.manual_seed(0)
    M, N, K = 16, 640, 1280
    A = (torch.randn(M, K, device="musa", dtype=torch.bfloat16) * 0.1)
    Bq = torch.randint(0, 256, (N, K // 2), device="musa", dtype=torch.uint8)
    C = torch.zeros(M, N, device="musa", dtype=torch.float32)
    gemm[(triton.cdiv(N, 64),)](A, Bq, C, M, N, K, BLOCK_M=16, BLOCK_N=64,
                                BLOCK_K=128, USE_FP8=use_fp8)
    torch.musa.synchronize()
    r = ref(A, Bq)
    err = (C - r).abs().max().item()
    rel = err / (r.abs().max().item() + 1e-9)
    tag = "fp8" if use_fp8 else "bf16"
    print(f"[{tag}] max_abs_err={err:.6f} rel={rel:.3e} finite={bool(torch.isfinite(C).all())}")


run(False)
run(True)
print("DOT_MODES_DONE")
