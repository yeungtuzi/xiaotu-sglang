import torch, triton, sys
import triton.language as tl
print("triton", triton.__version__)
has = [n for n in dir(tl) if "float8" in n.lower()]
print("fp8 dtypes:", has)

@triton.jit
def k(x_ptr, o_ptr, N: tl.constexpr):
    i = tl.arange(0, N)
    v = tl.load(x_ptr + i).to(tl.float32)
    q = tl.minimum(tl.maximum(v / 2.0, -448.0), 448.0).to(tl.float8e4nv)
    tl.store(o_ptr + i, q.to(tl.uint8, bitcast=True))

x = torch.randn(512, device="musa", dtype=torch.float32)
o = torch.empty(512, device="musa", dtype=torch.uint8)
try:
    k[(1,)](x, o, N=512)
    torch.musa.synchronize()
    ref = (x / 2.0).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
    print("fp8 cast identical:", bool((o == ref).all()), "diff:", int((o != ref).sum()))
except Exception as e:
    print("FAILED:", type(e).__name__, str(e)[:300])
