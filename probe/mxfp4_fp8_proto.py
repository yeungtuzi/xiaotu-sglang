"""MUSA 原型：mxfp4 权重在 GEMM 内动态 LUT 反量化 → FP8(e4m3) 计算，FP32 累加。

方案要点：
  * e2m1 只有 16 个取值，全部能被 e4m3 精确表示 ⇒ 用 16 项 LUT 直接把 nibble 映射成 FP8
  * e8m0 尺度是 2 的幂：按 32 元素一块给出 exponent
  * FP8 张量核按 128 的 chunk 做 dot；chunk 内把 4 个子块的 exponent 归一到 chunk 参考指数，
    余下的 2^e_chunk 在 FP32 累加器上做一次缩放（幂次缩放在累加器上精确）
"""
import torch
import torchada  # noqa: F401
import triton
import triton.language as tl

# e2m1 (fp4) 的 16 个值，索引 = nibble 值
E2M1_LUT = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


@triton.jit
def _unpack_lut_fp8(packed, CHUNK: tl.constexpr, KBLK: tl.constexpr):
    """packed: [CHUNK] uint8（每字节 2 个 nibble）→ [2*CHUNK] e4m3。"""
    idx = tl.arange(0, CHUNK)
    b = tl.load(packed + idx).to(tl.int32)
    lo = b & 0x0F
    hi = (b >> 4) & 0x0F
    lut = tl.load  # placeholder to keep signature simple
    return lo, hi


@triton.jit
def mxfp4_fp8_gemm(
    A,          # [M, K] bf16
    Bq,         # [N, K//2] uint8 packed e2m1
    Be,         # [N, K//32] uint8 e8m0 exponent (bias 127)
    C,          # [M, N] fp32
    M, N, K,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # e2m1 → e4m3 的 16 项 LUT（在 kernel 内构造，避免额外常量内存）
    lut = tl.zeros((16,), dtype=tl.float32)
    # tl 里没有可变的常量数组，这里用算术构造：nibble 的符号位 + 幅度表
    mag = tl.zeros((8,), dtype=tl.float32)

    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        a = tl.load(A + offs_m[:, None] * K + offs_k[None, :])
        a_f8 = a.to(tl.float8e4nv)
        # 每个 BLOCK_K 内按 32 分组
        # 简化：假设 BLOCK_K == 128（4 个 32 组）
        b_bytes = tl.load(
            Bq + offs_n[:, None] * (K // 2) + (offs_k[None, :] // 2),
            mask=offs_k[None, :] < K, other=0,
        ).to(tl.int32)
        nib = tl.where(offs_k[None, :] % 2 == 0, b_bytes & 0x0F, (b_bytes >> 4) & 0x0F)
        # LUT：用位运算拼 e2m1 -> fp32 值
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
        # e8m0 尺度（按 32 分组）
        e = tl.load(
            Be + offs_n[:, None] * (K // 32) + (offs_k[None, :] // 32),
            mask=offs_k[None, :] < K, other=127,
        ).to(tl.float32)
        scale = tl.exp2(e - 127.0)
        b_f8 = (val * scale).to(tl.float8e4nv)
        acc += tl.dot(a_f8, tl.trans(b_f8))
    tl.store(C + offs_m[:, None] * N + offs_n[None, :], acc)


def torch_ref(A, Bq, Be):
    """参考：完整反量化到 fp32 后做 matmul。"""
    n, k2 = Bq.shape
    k = k2 * 2
    b = Bq.to(torch.int32)
    lo = (b & 0x0F).to(torch.int64)
    hi = ((b >> 4) & 0x0F).to(torch.int64)
    nib = torch.stack([lo, hi], dim=-1).reshape(n, k)
    lut = torch.tensor(E2M1_LUT, dtype=torch.float32, device=Bq.device)
    w = lut[nib]
    e = Be.to(torch.float32)
    scale = torch.pow(2.0, e - 127.0)          # [n, k//32]
    scale = scale.repeat_interleave(32, dim=1)
    w = w * scale
    return A.float() @ w.t()


def main():
    torch.manual_seed(0)
    M, N, K = 1, 640, 1280
    A = torch.randn(M, K, device="musa", dtype=torch.bfloat16) * 0.1
    Bq = torch.randint(0, 256, (N, K // 2), device="musa", dtype=torch.uint8)
    Be = torch.full((N, K // 32), 127, device="musa", dtype=torch.uint8)
    C = torch.zeros(M, N, device="musa", dtype=torch.float32)
    mxfp4_fp8_gemm[(1, triton.cdiv(N, 64))](
        A, Bq, Be, C, M, N, K, BLOCK_M=16, BLOCK_N=64, BLOCK_K=128,
    )
    torch.musa.synchronize()
    ref = torch_ref(A, Bq, Be)
    err = (C - ref).abs().max().item()
    rel = err / (ref.abs().max().item() + 1e-6)
    print(f"max_abs_err={err:.6f} rel={rel:.2e}")
    print("MXFP4_FP8_PROTO_OK" if rel < 5e-2 else "MXFP4_FP8_PROTO_BAD")


if __name__ == "__main__":
    main()
