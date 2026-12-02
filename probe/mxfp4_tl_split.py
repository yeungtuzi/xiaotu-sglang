"""Isolate where the 47 ms goes: decode loop, T.gemm, or the copies."""
import os, sys, time
import torch
sys.path.insert(0, "/h/probe")
import tilelang
import tilelang.language as T

BN, KB, MPAD = 128, 32, 16
N, K, B = 4608, 5120, 6
NKB, NBB = K // KB, KB // 2

def build(mode, bn=BN, threads=128, stages=3):
    @tilelang.jit(out_idx=[-1])
    def _b():
        @T.prim_func
        def main(
            X: T.Tensor((B, MPAD, K), "bfloat16"),
            PT: T.Tensor((B, K // 2, N), "uint8"),
            S: T.Tensor((B, N // 32, NKB), "float32"),
            Out: T.Tensor((B, 1, N), "bfloat16"),
        ):
            nb = T.ceildiv(N, bn)
            with T.Kernel(B * nb, threads=threads) as pid:
                be = pid // nb
                bx = pid % nb
                acc = T.alloc_fragment((MPAD, bn), "float32")
                part = T.alloc_fragment((MPAD, bn), "float32")
                x_s = T.alloc_shared((MPAD, KB), "bfloat16")
                w_s = T.alloc_shared((KB, bn), "bfloat16")
                p_s = T.alloc_shared((NBB, bn), "uint8")
                s_s = T.alloc_shared((bn // 32,), "float32")
                T.clear(acc)
                for kk in T.Pipelined(NKB, num_stages=stages):
                    for _j in T.Parallel(bn // 32):
                        s_s[_j] = S[be, bx * bn // 32 + _j, kk]
                    T.copy(X[be, 0, kk * KB], x_s)
                    T.copy(PT[be, kk * NBB, bx * bn], p_s)
                    if mode != "nodecode":
                        for i, j in T.Parallel(KB, bn):
                            by = p_s[i // 2, j].astype("int32")
                            nib = (by >> ((i % 2) * 4)) & 0xF
                            m = nib & 0x7
                            bits = T.if_then_else(
                                m >= 2,
                                ((126 + (m >> 1)) << 7) | ((m & 1) << 6),
                                T.if_then_else(m == 1, 0x3F00, 0)) | ((nib & 0x8) << 12)
                            w_s[i, j] = T.reinterpret(bits.astype("uint16"), "bfloat16")
                    else:
                        for i, j in T.Parallel(KB, bn):
                            w_s[i, j] = p_s[i // 2, j].astype("bfloat16")
                    if mode != "nogemm":
                        T.clear(part)
                        T.gemm(x_s, w_s, part)
                        for i, j in T.Parallel(MPAD, bn):
                            acc[i, j] += part[i, j] * s_s[j // 32]
                    else:
                        for i, j in T.Parallel(MPAD, bn):
                            acc[i, j] += w_s[i % KB, j]
                for j in T.Parallel(bn):
                    Out[be, 0, bx * bn + j] = acc[0, j].astype("bfloat16")
        return main
    return _b()

dev = torch.device("musa", 0); torch.musa.set_device(0)
packed = torch.randint(0, 256, (B, N, K // 2), dtype=torch.uint8).to(dev)
pt = packed.transpose(1, 2).contiguous()
s = torch.full((B, N // 32, NKB), 1.0, dtype=torch.float32, device=dev)
x = torch.randn(B, MPAD, K, dtype=torch.bfloat16, device=dev)
for mode in ("full", "nodecode", "nogemm"):
    k = build(mode)
    for _ in range(3): k(x, pt, s)
    torch.musa.synchronize(); t0 = time.perf_counter()
    for _ in range(10): k(x, pt, s)
    torch.musa.synchronize(); us = (time.perf_counter() - t0) / 10 * 1e6
    print(f"{mode:>9}: {us:9.1f} us  ({B * (N * K // 2) / 1e6:.0f} MB -> {B * (N * K // 2) / 1e6 / us * 1e3:.0f} GB/s)", flush=True)
