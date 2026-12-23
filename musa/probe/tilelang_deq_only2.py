"""诊断 2：按字节循环展开 lo/hi，避免 kk//2 在向量化循环里。"""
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
        with T.Kernel(T.ceildiv(N, bn), threads=128) as by:
            Wt = T.alloc_shared((bn, K // 2), "uint8")
            Ot = T.alloc_shared((bn, K), "float16")
            T.copy(W[by * bn, 0], Wt)
            for nn, kb in T.Parallel(bn, K // 2):
                byte = Wt[nn, kb]
                sc = S[by * bn + nn, kb // 16]
                f = L8[sc]
                Ot[nn, 2 * kb] = (L4[byte & 15] * f).astype("float16")
                Ot[nn, 2 * kb + 1] = (L4[byte >> 4] * f).astype("float16")
            T.copy(Ot, OUT[by * bn, 0])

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
kern = _deq(N, K, 64)
kern(W, S, L4, L8, OUT)
torch.musa.synchronize()
lo = L4[(W & 0xF).long()]
hi = L4[((W >> 4) & 0xF).long()]
ref = (torch.stack((lo, hi), -1).reshape(N, K) * L8[S.long()].repeat_interleave(32, dim=1)).half()
err = float((OUT.float() - ref.float()).abs().max())
print(f"deq2 max_err={err:.4e}")
if err > 1e-3:
    bad = (OUT.float() - ref.float()).abs().argmax().item()
    n, k = bad // K, bad % K
    print(f"  n={n} k={k} got={float(OUT[n,k])} ref={float(ref[n,k])}")
