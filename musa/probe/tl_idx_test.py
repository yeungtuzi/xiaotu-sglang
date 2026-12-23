"""TileLang 索引/存储映射测试：写常量，检查布局是否正确。"""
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
                        Bd[n, wb * 32 + jj] = 1.0 + wb
                T.copy(Bd, OUT[by * bn, k0 * bk])

    return main


@tilelang.jit
def _bits_test(N, K, bn, bk):
    """写 nib->bits 的结果，用于比对算术。"""
    @T.prim_func
    def main(W: T.Tensor((N, K // 2), "uint8"), OUT: T.Tensor((N, K), "float16")):
        with T.Kernel(T.ceildiv(N, bn), threads=256) as by:
            Wb = T.alloc_shared((bn, bk // 2), "uint8")
            Bd = T.alloc_shared((bn, bk), "float16")
            for k0 in T.serial(T.ceildiv(K, bk)):
                T.copy(W[by * bn, k0 * (bk // 2)], Wb)
                for n, wb in T.Parallel(bn, bk // 32):
                    for jj in range(32):
                        byte = Wb[n, wb * 16 + (jj // 2)]
                        nib = (byte >> (4 * (jj % 2))) & 15
                        Bd[n, wb * 32 + jj] = nib.astype("float16")
                T.copy(Bd, OUT[by * bn, k0 * bk])

    return main


dev = "musa"
N, K = 64, 512
OUT = torch.zeros(N, K, device=dev, dtype=torch.float16)
_fill(N, K, 64, 128)(OUT)
torch.musa.synchronize()
# 期望：k 在 [wb*32, wb*32+32) 区间内值为 1+wb，wb = k//32
exp = (torch.arange(K, device=dev) // 32).float() + 1.0
ok = torch.allclose(OUT.float(), exp[None, :].expand(N, K), atol=1e-3)
print("fill layout ok =", ok, " got[0,:5]=", OUT[0, :5].tolist(), " exp[0,:5]=", exp[:5].tolist(), flush=True)

W = torch.randint(0, 256, (N, K // 2), device=dev, dtype=torch.uint8)
OUT2 = torch.zeros(N, K, device=dev, dtype=torch.float16)
_bits_test(N, K, 64, 128)(W, OUT2)
torch.musa.synchronize()
ref = torch.stack(((W & 0xF), ((W >> 4) & 0xF)), -1).reshape(N, K).float()
print("nib map ok =", bool(torch.equal(OUT2.float(), ref)), " got=", OUT2[0, :6].tolist(), " ref=", ref[0, :6].tolist(), flush=True)
