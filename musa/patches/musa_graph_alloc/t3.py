import sys
sys.path.insert(0, "/home/mccuseradmin/s5000/arena_alloc")
import torchada, install_arena_alloc as iaa, torch
iaa.install(arena_mb=1024)
d = "musa:0"
case = sys.argv[1]
w = torch.randn(2560, 2560, device=d, dtype=torch.bfloat16)
x = torch.randn(16, 2560, device=d, dtype=torch.bfloat16)
o = torch.empty(16, 2560, device=d, dtype=torch.bfloat16)
fn = {
    "alloc": lambda: torch.empty(4 * 1024 * 1024, device=d),
    "linear": lambda: torch.nn.functional.linear(x, w),
    "mm_out": lambda: torch.mm(x, w, out=o),
    "embedding": lambda: torch.nn.functional.embedding(torch.tensor([1, 2], device=d), w[:4]),
    "silu": lambda: torch.nn.functional.silu(x),
}[case]
for _ in range(3): fn()
torch.musa.synchronize()
iaa.set_capture(True)
try:
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.musa.synchronize(); iaa.set_capture(False)
    g.replay(); torch.musa.synchronize()
    print(f"OK   {case} {iaa.stats()}", flush=True)
except Exception as e:
    iaa.set_capture(False)
    print(f"FAIL {case}: {str(e).splitlines()[0][:80]} {iaa.stats()}", flush=True)
