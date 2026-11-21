"""Triton 分组 GEMM：MXFP4 权重 + 寄存器内向量化反量化 + tl.dot fp16。

权重按 int32 字装载（每字 8 个 nibble），用 [BN, BK/8, 8] 广播位运算 + reshape 得到
[BN, BK] fp16，避免 interleave 顺序问题。
"""
import time

import torch
import triton
import triton.language as tl


@triton.jit
def _moe_gemm(
    A, W, S, EXP, C,
    K: tl.constexpr, N: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    W_E, W_N, S_E, S_N,
):
    """A[P,K] fp16, W[E,N,K/8] int32 视图, S[E,N,K/32] uint8, EXP[nblk] int32 -> C[P,N]"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    e = tl.load(EXP + pid_m)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    j = tl.arange(0, 8)[None, None, :]
    for k0 in range(0, K, BK):
        # 激活 [BM, BK]
        a = tl.load(A + rows[:, None] * K + k0 + tl.arange(0, BK)[None, :])
        # 权重：[BN, BK/8] int32 -> [BN, BK/8, 8] nibble
        w32 = tl.load(
            W + e * W_E + cols[:, None] * W_N + (k0 // 8) + tl.arange(0, BK // 8)[None, :]
        )
        byte = (w32[:, :, None] >> (8 * (j // 2))) & 0xFF
        nib = (byte >> (4 * (j % 2))) & 0xF
        m = nib & 7
        sgn = (nib >> 3) & 1
        bits = ((14 + (m >> 1)) << 10) | ((m & 1) << 9)
        bits = tl.where(m >= 2, bits, tl.where(m == 1, 0x3800, 0)) | (sgn << 15)
        # 尺度：每 32 个 k 一个，即每 4 个 int32 字
        sc = tl.load(
            S + e * S_E + cols[:, None] * S_N + (k0 // 32) + tl.arange(0, BK // 32)[None, :]
        ).to(tl.int32)                                                    # [BN, BK/32]
        sc3 = tl.reshape(tl.broadcast_to(sc[:, :, None], (BN, BK // 32, 4)), (BN, BK // 8, 1))
        bits = bits + ((sc3 - 127) << 10)
        w = tl.reshape(bits.to(tl.uint16), (BN, BK)).to(tl.float16, bitcast=True)
        acc += tl.dot(a.to(tl.float16), tl.trans(w))
    tl.store(C + rows[:, None] * N + cols[None, :], acc)


def main():
    dev = "musa"
    E, N, K = 512, 1280, 2560
    P = 9216                      # 每层 prefill 的 pair 数（9003 向上取整）
    BM, BN, BK = 64, 64, 64
    import os as _os
    _cfgs = _os.environ.get("CFGS", "64,64,64").split(";")
    Wb = torch.randint(0, 256, (E, N, K // 2), device=dev, dtype=torch.uint8)
    W32 = Wb.view(torch.int32)    # [E, N, K/8]
    S = torch.full((E, N, K // 32), 127, device=dev, dtype=torch.uint8)
    A = (torch.randn(P, K, device=dev) * 0.1).to(torch.float16)
    EXP = (torch.arange(P // BM, device=dev, dtype=torch.int32) % E).contiguous()
    C = torch.zeros(P, N, device=dev, dtype=torch.float32)

    results = []
    for cfg in _cfgs:
        parts = [int(x) for x in cfg.split(",")]
        BM, BN, BK = parts[:3]
        nw = parts[3] if len(parts) > 3 else 4
        ns = parts[4] if len(parts) > 4 else 3
        grid = (P // BM, N // BN)
        args = (A, W32, S, EXP, C, K, N, BM, BN, BK,
                W32.stride(0), W32.stride(1), S.stride(0), S.stride(1))
        try:
            _moe_gemm[grid](*args, num_warps=nw, num_stages=ns)
            torch.musa.synchronize()
        except Exception as ex:
            print(f"  {cfg}: FAIL {type(ex).__name__}: {str(ex)[:90]}", flush=True)
            continue
        for _ in range(2):
            _moe_gemm[grid](*args, num_warps=nw, num_stages=ns)
        torch.musa.synchronize()
        t0 = time.perf_counter()
        R = 20
        for _ in range(R):
            _moe_gemm[grid](*args, num_warps=nw, num_stages=ns)
        torch.musa.synchronize()
        ms = (time.perf_counter() - t0) / R * 1e3
        print(f"  BM={BM} BN={BN} BK={BK} w={nw} s={ns}: {ms:.3f} ms  {2*P*N*K/ms/1e9:.1f} TFLOPS  -> 48层 {ms*48:.0f} ms", flush=True)
    C.zero_()
    BM, BN, BK = [int(x) for x in _cfgs[0].split(",")[:3]]

    # 参考（只校验前 4 个 m-block）
    e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                         -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], device=dev)
    maxerr = 0.0
    for blk in range(4):
        e = int(EXP[blk])
        lo = e2m1[(Wb[e] & 0xF).long()]
        hi = e2m1[((Wb[e] >> 4) & 0xF).long()]
        wd = torch.stack((lo, hi), -1).reshape(N, K).float()
        ref = A[blk * BM:(blk + 1) * BM].float() @ wd.T
        got = C[blk * BM:(blk + 1) * BM].float()
        maxerr = max(maxerr, float((got - ref).abs().max() / ref.abs().max()))
    print(f"rel_err={maxerr:.3e}", flush=True)

    for _ in range(2):
        _moe_gemm[grid](*args)
    torch.musa.synchronize()
    t0 = time.perf_counter()
    R = 20
    for _ in range(R):
        _moe_gemm[grid](*args)
    torch.musa.synchronize()
    ms = (time.perf_counter() - t0) / R * 1e3
    print(f"BM={BM} BN={BN} BK={BK}: {ms:.3f} ms  {2*P*N*K/ms/1e9:.1f} TFLOPS", flush=True)
    print(f"=> 48 层 MoE 预计 {ms*48:.0f} ms（当前库内核 678 ms）", flush=True)


main()
