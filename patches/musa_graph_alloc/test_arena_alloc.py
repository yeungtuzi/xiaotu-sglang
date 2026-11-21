"""验证 pluggable arena allocator：捕获期能否真实分配（含 C++ 内部的 F.linear）。"""
import sys, time
sys.path.insert(0, "/home/mccuseradmin/s5000/arena_alloc")
import torchada  # noqa
import install_arena_alloc as iaa
import torch

iaa.install(arena_mb=2048)
d = "musa:0"
w = torch.randn(2560, 2560, device=d, dtype=torch.bfloat16)
x = torch.randn(16, 2560, device=d, dtype=torch.bfloat16)
o_t = torch.empty(16, 4096, device=d, dtype=torch.bfloat16)

def body():
    a = torch.nn.functional.linear(x, w)            # C++ 内部自行分配
    b = torch.empty(4 * 1024 * 1024, device=d)      # 纯分配
    c = torch.nn.functional.embedding(torch.tensor([1, 2], device=d), w[:4])
    return a, b, c

for _ in range(3):
    body()
torch.musa.synchronize()
iaa.set_capture(True)
g = torch.cuda.CUDAGraph()
try:
    with torch.cuda.graph(g):
        out = body()
    torch.musa.synchronize()
    iaa.set_capture(False)
    g.replay(); torch.musa.synchronize()
    print("OK 捕获+重放成功，allocator 统计:", iaa.stats(), flush=True)
except Exception as e:
    iaa.set_capture(False)
    print(f"FAIL {type(e).__name__}: {str(e).splitlines()[0][:120]}", flush=True)
    print("统计:", iaa.stats(), flush=True)
