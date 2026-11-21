"""诊断：TileLang 只做 MXFP4->fp16 反量化，对比参考。"""
import torch
import tilelang
import tilelang.language as T


@tilelang.jit
def _deq(N, K, bn, bk):
    @T.prim_func
    def main(
        W: T.Tensor((N, K // 2), "uint8"),
        S: T.Tensor((N, K // 32), "uint8"),
        L4: T.Tensor((16,), "float32"),
        L8: T.Tensor((256,), "float32"),
        OUT: T.Tensor((N, K), "float16"),
    ):
        with T.Kernel(T.ceildiv(K, bk), T.ceildiv(N, bn), threads=128) as (bx, by):
            Wt = T.alloc_shared((bn, bk // 2), "uint8")
            Ot = T.alloc_shared((bn, bk), "float16")
            T.copy(W[by * bn, bx * (bk // 2)], Wt)
            for nn, kk in T.Parallel(bn, bk):
                byte = Wt[nn, kk // 2]
                nib = (byte >> (4 * (kk % 2))) & 15
                sc = S[by * bn + nn, bx * (bk // 32) + kk // 32]
                Ot[nn, kk] = (L4[nib] * L8[sc]).astype("float16")
            T.copy(Ot, OUT[by * bn, bx * bk])

    return main


dev = "musa"
N, K = 640, 2560
W = torch.randint(0, 256, (N, K // 2), device=dev, dtype=torch.uint8)
S = torch.full((N, K // 32), 127, device=dev, dtype=torch.uint8)
OUT = torch.zeros(N, K, device=dev, dtype=torch.float16)
e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], device=dev)
L4 = e2m1.float()
L8 = torch.exp2(torch.arange(256, device=dev, dtype=torch.float32) - 127)
kern = _deq(N, K, 64, 64)
kern(W, S, L4, L8, OUT)
torch.musa.synchronize()

lo = L4[(W & 0xF).long()]
hi = L4[((W >> 4) & 0xF).long()]
ref = torch.stack((lo, hi), -1).reshape(N, K) * L8[S.long()].repeat_interleave(32, dim=1)
ref = ref.half()
err = float((OUT.float() - ref.float()).abs().max())
print(f"deq only max_err={err:.4e}")
if err > 1e-3:
    bad = (OUT.float() - ref.float()).abs().argmax().item()
    n, k = bad // K, bad % K
    print(f"  首个错误位置 n={n} k={k}: got={float(OUT[n,k]):.4f} ref={float(ref[n,k]):.4f}")
    print(f"  W[{n}, {k//2}]={int(W[n, k//2])} nib={(int(W[n,k//2]) >> (4*(k%2))) & 15}")
    print(f"  周围 got={OUT[n, max(0,k-3):k+4].tolist()}")
    print(f"  周围 ref={ref[n, max(0,k-3):k+4].tolist()}")
