"""prefill 形状下 fp8 vs bf16 库 GEMM 吞吐。"""
import time

import torch

dev = "musa"
M, K, N = 13487, 2560, 2560


def bench(fn, R=5):
    for _ in range(2):
        fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(R):
        fn()
    torch.musa.synchronize()
    return (time.perf_counter() - t0) / R


x_bf = (torch.randn(M, K, device=dev) * 0.1).to(torch.bfloat16)
w_bf = (torch.randn(N, K, device=dev) * 0.02).to(torch.bfloat16)
fl = 2 * M * N * K

t_bf = bench(lambda: torch.nn.functional.linear(x_bf, w_bf))
print(f"bf16 linear: {t_bf*1e3:7.2f} ms  {fl/t_bf/1e12:6.1f} TFLOPS", flush=True)

ok = False
try:
    x_f8 = x_bf.to(torch.float8_e4m3fn)
    w_f8 = w_bf.to(torch.float8_e4m3fn)
    y = torch.nn.functional.linear(x_f8, w_f8)
    torch.musa.synchronize()
    print("fp8 F.linear dispatched, out dtype:", y.dtype, flush=True)
    ref = (x_bf.float() @ w_bf.float().T)
    got = y.float()
    print(f"  fp8 vs bf16 rel_err = {float((got-ref).abs().max()/ref.abs().max()):.3e}", flush=True)
    ok = True
except Exception as ex:
    print(f"fp8 F.linear FAIL: {type(ex).__name__}: {str(ex)[:110]}", flush=True)

if ok:
    t_f8 = bench(lambda: torch.nn.functional.linear(x_f8, w_f8))
    print(f"fp8  linear: {t_f8*1e3:7.2f} ms  {fl/t_f8/1e12:6.1f} TFLOPS  speedup={t_bf/t_f8:.2f}x", flush=True)

# tilelang fp8 对照（早期测过 257-305 TFLOPS）
try:
    import tilelang
    import tilelang.language as T

    @tilelang.jit
    def mm(M_, N_, K_, bm, bn, bk):
        @T.prim_func
        def main(A: T.Tensor((M_, K_), "float8_e4m3"), B: T.Tensor((K_, N_), "float8_e4m3"),
                 C: T.Tensor((M_, N_), "bfloat16")):
            with T.Kernel(T.ceildiv(N_, bn), T.ceildiv(M_, bm), threads=128) as (bx, by):
                As = T.alloc_shared((bm, bk), "float8_e4m3")
                Bs = T.alloc_shared((bk, bn), "float8_e4m3")
                Cf = T.alloc_fragment((bm, bn), "float32")
                T.clear(Cf)
                for k0 in T.serial(T.ceildiv(K_, bk)):
                    T.copy(A[by * bm, k0 * bk], As)
                    T.copy(B[k0 * bk, bx * bn], Bs)
                    T.gemm(As, Bs, Cf)
                T.copy(Cf, C[by * bm, bx * bn])

        return main

    a = torch.randn(M, K, device=dev).to(torch.float8_e4m3fn)
    b = torch.randn(K, N, device=dev).to(torch.float8_e4m3fn)
    c = torch.zeros(M, N, device=dev, dtype=torch.bfloat16)
    k1 = mm(M, N, K, 128, 128, 64)
    k1(a, b, c)
    torch.musa.synchronize()
    t_tl = bench(lambda: k1(a, b, c), R=3)
    print(f"tilelang fp8: {t_tl*1e3:7.2f} ms  {fl/t_tl/1e12:6.1f} TFLOPS  speedup={t_bf/t_tl:.2f}x", flush=True)
except Exception as ex:
    print(f"tilelang fp8 FAIL: {type(ex).__name__}: {str(ex)[:110]}", flush=True)
