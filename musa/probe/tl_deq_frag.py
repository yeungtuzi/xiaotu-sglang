"""TileLang 反量化：先写 fragment，再 T.copy 到 shared。"""
import torch
import tilelang
import tilelang.language as T


@tilelang.jit
def _deq(N, K, bn, bk):
    @T.prim_func
    def main(W: T.Tensor((N, K // 2), "uint8"), OUT: T.Tensor((N, K), "float16")):
        with T.Kernel(T.ceildiv(N, bn), threads=256) as by:
            Wb = T.alloc_shared((bn, bk // 2), "uint8")
            Cf = T.alloc_fragment((bn, bk), "float16")
            Bd = T.alloc_shared((bn, bk), "float16")
            for k0 in T.serial(T.ceildiv(K, bk)):
                T.copy(W[by * bn, k0 * (bk // 2)], Wb)
                for n, wb in T.Parallel(bn, bk // 32):
                    for jj in range(32):
                        byte = Wb[n, wb * 16 + (jj // 2)]
                        nib = (byte >> (4 * (jj % 2))) & 15
                        m = nib & 7
                        sgn = (nib >> 3) & 1
                        bits = ((14 + (m >> 1)) << 10) | ((m & 1) << 9)
                        bits = T.if_then_else(m >= 2, bits, T.if_then_else(m == 1, 0x3800, 0))
                        bits = bits | (sgn << 15)
                        Cf[n, wb * 32 + jj] = T.reinterpret("float16", bits.astype("uint16"))
                T.copy(Cf, Bd)
                T.copy(Bd, OUT[by * bn, k0 * bk])

    return main


dev = "musa"
N, K = 64, 2560
W = torch.randint(0, 256, (N, K // 2), device=dev, dtype=torch.uint8)
OUT = torch.zeros(N, K, device=dev, dtype=torch.float16)
try:
    _deq(N, K, 64, 128)(W, OUT)
    torch.musa.synchronize()
except Exception as ex:
    print(f"FAIL {type(ex).__name__}: {str(ex)[:200]}", flush=True)
    raise SystemExit(0)
e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], device=dev)
lo = e2m1[(W & 0xF).long()]
hi = e2m1[((W >> 4) & 0xF).long()]
ref = torch.stack((lo, hi), -1).reshape(N, K).half()
print(f"frag deq max_err={float((OUT.float()-ref.float()).abs().max()):.4e}", flush=True)
