"""定位第一处失配。"""
import torch
import tilelang
import tilelang.language as T


@tilelang.jit
def _fill(N, K, bn, bk):
    @T.prim_func
    def main(OUT: T.Tensor((N, K), "float16")):
        with T.Kernel(T.ceildiv(N, bn), threads=256) as by:
            Bd = T.alloc_shared((bn, bk), "float16")
            for k0 in T.serial(T.ceildiv(K, bk)):
                for n, wb in T.Parallel(bn, bk // 32):
                    for jj in range(32):
                        Bd[n, wb * 32 + jj] = 1.0 + wb + k0 * 10
                T.copy(Bd, OUT[by * bn, k0 * bk])

    return main


dev = "musa"
N, K = 64, 512
OUT = torch.zeros(N, K, device=dev, dtype=torch.float16)
_fill(N, K, 64, 128)(OUT)
torch.musa.synchronize()
exp = ((torch.arange(K, device=dev) % 128) // 32).float() + 1.0 + (torch.arange(K, device=dev) // 128) * 10
exp = exp[None, :].expand(N, K)
diff = (OUT.float() - exp).abs() > 1e-3
print("num mismatch =", int(diff.sum()), "/", N * K, flush=True)
if diff.any():
    idx = diff.nonzero()[0]
    n, k = int(idx[0]), int(idx[1])
    print(f"first at n={n} k={k}: got={float(OUT[n,k])} exp={float(exp[n,k])}")
    print(" got row0[:8] =", OUT[n, :8].tolist())
    print(" exp row0[:8] =", exp[n, :8].tolist())
    print(" got k=120..136 =", OUT[n, 120:137].tolist())
    print(" exp k=120..136 =", exp[n, 120:137].tolist())
