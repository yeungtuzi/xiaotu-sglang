"""Does the Triton e2m1 bit-construction alone decode correctly on MUSA?"""
import sys
import torch, triton
import triton.language as tl
sys.path.insert(0, "/h/probe")

@triton.jit
def _deq_e2m1(nib):
    m = nib & 0x7
    sgn = (nib >> 3) & 0x1
    magic = ((14 + (m >> 1)) << 10) | ((m & 1) << 9)
    v = tl.where(m >= 2, magic, tl.where(m == 1, 0x3800, 0)) | (sgn << 15)
    return v.to(tl.uint16).to(tl.float16, bitcast=True)

@triton.jit
def _k(nib_ptr, out_ptr, N: tl.constexpr):
    i = tl.arange(0, N)
    nib = tl.load(nib_ptr + i).to(tl.int32)
    tl.store(out_ptr + i, _deq_e2m1(nib).to(tl.float32))

dev = torch.device("musa", 0); torch.musa.set_device(0)
nib = torch.arange(16, dtype=torch.uint8, device=dev)
out = torch.empty(16, dtype=torch.float32, device=dev)
_k[(1,)](nib, out, 16)
got = out.cpu()
want = torch.tensor([0,0.5,1,1.5,2,3,4,6,0,-0.5,-1,-1.5,-2,-3,-4,-6], dtype=torch.float32)
print("got :", got.tolist())
print("want:", want.tolist())
print("MATCH" if torch.allclose(got, want) else "MISMATCH")
