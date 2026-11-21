"""fp8 vs bf16 tl.dot 配置扫描（BK、num_stages、BM/BN），看两者峰值差。"""
import time, torch, triton, triton.language as tl
d = "musa:0"
@triton.jit
def gemm(a_ptr, b_ptr, c_ptr, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM); rn = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        a = tl.load(a_ptr + rm[:, None] * K + rk[None, :])
        b = tl.load(b_ptr + rk[:, None] * N + rn[None, :])
        acc += tl.dot(a, b, out_dtype=tl.float32)
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.bfloat16))

M = N = K = 4096
best = {}
for dt, name in ((torch.float8_e4m3fn, "fp8"), (torch.bfloat16, "bf16")):
    a = torch.randn(M, K, device=d, dtype=torch.bfloat16).to(dt)
    b = torch.randn(K, N, device=d, dtype=torch.bfloat16).to(dt)
    c = torch.empty(M, N, device=d, dtype=torch.bfloat16)
    for (bm, bn, bk, ns, nw) in ((128,128,64,1,4),(128,128,64,3,4),(128,256,64,3,8),(256,128,64,3,8),(128,128,128,3,8),(128,128,256,3,8)):
        try:
            g = (M//bm, N//bn)
            gemm[g](a, b, c, M, N, K, bm, bn, bk, num_warps=nw, num_stages=ns)
            torch.musa.synchronize()
            t0 = time.perf_counter(); rep = 3
            for _ in range(rep): gemm[g](a, b, c, M, N, K, bm, bn, bk, num_warps=nw, num_stages=ns)
            torch.musa.synchronize(); s = (time.perf_counter()-t0)/rep
            tf = 2*M*N*K/s/1e12
            print(f"{name} bm{bm} bn{bn} bk{bk} ns{ns} nw{nw}: {s*1e3:6.2f} ms {tf:6.1f} TFLOPS", flush=True)
            best[name] = max(best.get(name, 0), tf)
        except Exception as e:
            print(f"{name} bm{bm} bn{bn} bk{bk} ns{ns}: FAIL {str(e)[:60]}", flush=True)
print("best:", best, flush=True)
