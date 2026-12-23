"""MXFP4 decode via a 256-entry uint32 LUT: one byte in, one packed bf16 pair out.

The element-wise variant needs ~175 cycles per element because the branchy bit
construction blocks vectorisation. Here each thread reads one payload byte and writes
one uint32 (two bf16 values) into a *transposed* tile, so the store is contiguous and
branch-free; T.gemm then takes the tile with transpose_B.
"""
import sys, time
import torch
sys.path.insert(0, "/h/probe")
import tilelang
import tilelang.language as T

BN, KB, MPAD = 128, 32, 16
N, K, B = 4608, 5120, 6
NKB, NBB = K // KB, KB // 2

def _lut32():
    vt = torch.tensor([0,0.5,1,1.5,2,3,4,6,0,-0.5,-1,-1.5,-2,-3,-4,-6], dtype=torch.float32)
    b = vt.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    out = torch.zeros(256, dtype=torch.int64)
    for byte in range(256):
        lo = int(b[byte & 0xF]) | (int(b[(byte >> 4) & 0xF]) << 16)
        out[byte] = lo
    return out.to(torch.int32)

def build(bn=BN, threads=128, stages=3):
    @tilelang.jit(out_idx=[-1])
    def _b():
        @T.prim_func
        def main(
            X: T.Tensor((B, MPAD, K), "bfloat16"),
            PT: T.Tensor((B, K // 2, N), "uint8"),
            S: T.Tensor((B, N // 32, NKB), "float32"),
            LUT: T.Tensor((256,), "int32"),
            Out: T.Tensor((B, 1, N), "bfloat16"),
        ):
            nb = T.ceildiv(N, bn)
            with T.Kernel(B * nb, threads=threads) as pid:
                be = pid // nb
                bx = pid % nb
                acc = T.alloc_fragment((MPAD, bn), "float32")
                part = T.alloc_fragment((MPAD, bn), "float32")
                x_s = T.alloc_shared((MPAD, KB), "bfloat16")
                wT = T.alloc_shared((bn, KB), "bfloat16")
                wT32 = T.alloc_shared((bn, NBB), "int32")
                p_s = T.alloc_shared((NBB, bn), "uint8")
                lut_s = T.alloc_shared((256,), "int32")
                s_s = T.alloc_shared((bn // 32,), "float32")
                T.clear(acc)
                for t in T.Parallel(256):
                    lut_s[t] = LUT[t]
                for kk in T.Pipelined(NKB, num_stages=stages):
                    for _j in T.Parallel(bn // 32):
                        s_s[_j] = S[be, bx * bn // 32 + _j, kk]
                    T.copy(X[be, 0, kk * KB], x_s)
                    T.copy(PT[be, kk * NBB, bx * bn], p_s)
                    # one byte -> one uint32 (two bf16), contiguous along j
                    for q, j in T.Parallel(NBB, bn):
                        wT32[j, q] = lut_s[p_s[q, j]]
                    for j, i in T.Parallel(bn, NBB):
                        wT[j, 2 * i] = T.reinterpret((wT32[j, i] & 0xFFFF).astype("uint16"), "bfloat16")
                        wT[j, 2 * i + 1] = T.reinterpret(((wT32[j, i] >> 16) & 0xFFFF).astype("uint16"), "bfloat16")
                    T.clear(part)
                    T.gemm(x_s, wT, part, transpose_B=True)
                    for i, j in T.Parallel(MPAD, bn):
                        acc[i, j] += part[i, j] * s_s[j // 32]
                for j in T.Parallel(bn):
                    Out[be, 0, bx * bn + j] = acc[0, j].astype("bfloat16")

        return main
    return _b()

dev = torch.device("musa", 0); torch.musa.set_device(0)
lut = _lut32().to(dev)
VT = torch.tensor([0,0.5,1,1.5,2,3,4,6,0,-0.5,-1,-1.5,-2,-3,-4,-6], dtype=torch.float32)

def ref_of(packed, scales_u8, x):
    b, n, _ = packed.shape
    k = x.shape[2]
    by = packed.to(torch.long)
    lo = VT[((by & 15).cpu())].unsqueeze(2)
    hi = VT[(((by >> 4) & 15).cpu())].unsqueeze(2)
    w = torch.stack([lo, hi], dim=3).reshape(b, n, k)
    sc = torch.exp2(scales_u8.float().cpu() - 127.0).repeat_interleave(32, 1).repeat_interleave(32, 2)
    xr = x[:, 0].float().cpu()
    return torch.einsum("bnk,bk->bn", w * sc, xr)

torch.manual_seed(0)
packed = torch.randint(0, 256, (B, N, K // 2), dtype=torch.uint8).to(dev)
pt = packed.transpose(1, 2).contiguous()
su8 = torch.randint(120, 133, (B, N // 32, NKB), dtype=torch.uint8)
s = torch.exp2(su8.to(torch.float32) - 127.0).to(dev)
x = torch.randn(B, MPAD, K, dtype=torch.bfloat16, device=dev)
x[:, 0] = torch.randn(B, K, dtype=torch.bfloat16, device=dev)

kern = build()
out = kern(x, pt, s, lut).float().cpu()[:, 0]
ref = ref_of(packed, su8, x)
rel = ((out - ref).norm() / ref.norm()).item()
print(f"rel_L2={rel:.2e}  |ref|max={ref.abs().max():.0f}  NUMERICS {'PASS' if rel < 3e-2 else 'FAIL'}", flush=True)

for _ in range(3): kern(x, pt, s, lut)
torch.musa.synchronize(); t0 = time.perf_counter()
for _ in range(10): kern(x, pt, s, lut)
torch.musa.synchronize(); us = (time.perf_counter() - t0) / 10 * 1e6
mb = B * N * K / 2 / 1e6
print(f"w13 n={N} k={K} b={B}: {us:8.1f} us  {mb:.0f} MB  {mb / us * 1e3:6.0f} GB/s", flush=True)
