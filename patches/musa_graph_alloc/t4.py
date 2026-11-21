import sys
sys.path.insert(0, "/home/mccuseradmin/s5000/arena_alloc")
import torchada, install_arena_alloc as iaa, torch, triton, triton.language as tl
iaa.install(arena_mb=1024)
d = "musa:0"
x = torch.randn(4096, device=d, dtype=torch.bfloat16)

@triton.jit
def _k(a, o, BN: tl.constexpr):
    off = tl.arange(0, BN)
    tl.store(o + off, tl.load(a + off) * 2.0)

def body():
    out = torch.empty(4096, device=d, dtype=torch.bfloat16)   # arena bump
    _k[(1,)](x, out, 4096)
    return out

for _ in range(3): body()
torch.musa.synchronize()
iaa.set_capture(True)
try:
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        body()
    torch.musa.synchronize(); iaa.set_capture(False)
    g.replay(); torch.musa.synchronize()
    print("OK triton+alloc", iaa.stats(), flush=True)
except Exception as e:
    iaa.set_capture(False)
    print(f"FAIL {type(e).__name__}: {str(e).splitlines()[0][:90]}", iaa.stats(), flush=True)
