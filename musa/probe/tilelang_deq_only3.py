"""诊断 3：纯位运算反量化（无 LUT gather），kt 连续 store。"""
import torch
import tilelang
import tilelang.language as T


@tilelang.jit
def _deq(N, K, bn, bk):
    @T.prim_func
    def main(
        W: T.Tensor((N, K // 2), "uint8"),
        S: T.Tensor((N, K // 32), "uint8"),
        OUT: T.Tensor((N, K), "float16"),
    ):
        with T.Kernel(T.ceildiv(N, bn), threads=128) as by:
            Wt = T.alloc_shared((bn, K // 2), "uint8")
            Ot = T.alloc_shared((bn, K), "float16")
            T.copy(W[by * bn, 0], Wt)
            for nn, kk in T.Parallel(bn, K):
                byte = Wt[nn, kk // 2]
                nib = (byte >> (4 * (kk % 2))) * 1
                m = nib & 7
                sgn = (nib >> 3) & 1
                bits = ((14 + (m >> 1)) << 10) | ((m & 1) << 9)
                bits = T.if_then_else(m >= 2, bits, T.if_then_else(m == 1, 0x3800, 0))
                bits = bits | (sgn << 15)
                v = T.reinterpret("float16", bits.astype("uint16"))
                sc = S[by * bn + nn, kk // 32]
                scale = T.reinterpret("float16", ((sc.astype("int32") - 127 + 15) << 10).astype("uint16"))
                Ot[nn, kk] = v * scale
            T.copy(Ot, OUT[by * bn, 0])

    return main


dev = "musa"
N, K = 640, 2560
W = torch.randint(0, 256, (N, K // 2), device=dev, dtype=torch.uint8)
S = torch.full((N, K // 32), 127, device=dev, dtype=torch.uint8)
OUT = torch.zeros(N, K, device=dev, dtype=torch.float16)
kern = _deq(N, K, 64, 64)
kern(W, S, OUT)
torch.musa.synchronize()
e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], device=dev)
lo = e2m1[(W & 0xF).long()]
hi = e2m1[((W >> 4) & 0xF).long()]
ref = (torch.stack((lo, hi), -1).reshape(N, K) * torch.exp2(S.long().float() - 127).repeat_interleave(32, dim=1)).half()
err = float((OUT.float() - ref.float()).abs().max())
print(f"deq3 max_err={err:.4e}")
if err > 1e-2:
    bad = (OUT.float() - ref.float()).abs().argmax().item()
    n, k = bad // K, bad % K
    print(f"  n={n} k={k} got={float(OUT[n,k])} ref={float(ref[n,k])} byte={int(W[n,k//2])}")
