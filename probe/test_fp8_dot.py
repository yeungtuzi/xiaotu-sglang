"""最小验证：fp8 转换 + tl.dot 在 MUSA 上的正确性。"""
import torch
import triton
import triton.language as tl


@triton.jit
def _k(A, B, OUT, N: tl.constexpr):
    a = tl.load(A + tl.arange(0, 16)[:, None] * N + tl.arange(0, N)[None, :])
    b = tl.load(B + tl.arange(0, N)[:, None] * 16 + tl.arange(0, 16)[None, :])
    c = tl.dot(a.to(tl.float8e4nv), b.to(tl.float8e4nv))
    tl.store(OUT + tl.arange(0, 16)[:, None] * 16 + tl.arange(0, 16)[None, :], c)


@triton.jit
def _conv(A, OUT, N: tl.constexpr):
    i = tl.arange(0, N)
    a = tl.load(A + i)
    f8 = a.to(tl.float8e4nv)
    tl.store(OUT + i, f8.to(tl.float32))


N = 64
A = torch.randn(16, N, device="musa", dtype=torch.float32)
B = torch.randn(N, 16, device="musa", dtype=torch.float32)
OUT = torch.zeros(16, 16, device="musa", dtype=torch.float32)
_k[(1,)](A, B, OUT, N)
torch.musa.synchronize()
ref = (A.to(torch.float8_e4m3fn).float() @ B.to(torch.float8_e4m3fn).float())
print("dot rel_err:", ((OUT - ref).abs().max() / ref.abs().max()).item(), flush=True)

vals = torch.tensor([0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 448.0, -6.0, 0.001], device="musa", dtype=torch.float32)
out2 = torch.zeros(10, device="musa", dtype=torch.float32)
_conv[(1,)](vals, out2, 10)
torch.musa.synchronize()
ref2 = vals.to(torch.float8_e4m3fn).float()
print("conv kernel:", out2.tolist(), flush=True)
print("conv ref   :", ref2.tolist(), flush=True)
