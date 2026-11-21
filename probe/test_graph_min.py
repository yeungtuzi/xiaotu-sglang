"""最小图捕获可行性：triton kernel 序列 / 大 GEMM / MCCL all-reduce。"""
import torch
import triton
import triton.language as tl

dev = "musa"


@triton.jit
def _add1(X, N):
    pid = tl.program_id(0)
    offs = pid * 1024 + tl.arange(0, 1024)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    tl.store(X + offs, x + 1.0, mask=mask)


def try_capture(name, fn, n_warm=3):
    for _ in range(n_warm):
        fn()
    torch.musa.synchronize()
    try:
        g = torch.musa.CUDAGraph()
        with torch.musa.graph(g):
            for _ in range(3):
                fn()
        torch.musa.synchronize()
        # replay
        out_before = None
        g.replay()
        torch.musa.synchronize()
        print(f"{name:36s} CAPTURE OK", flush=True)
        return True
    except Exception as e:
        msg = str(e).split("\n")[0][:110]
        print(f"{name:36s} FAILED: {msg}", flush=True)
        return False


x = torch.zeros(4096, device=dev)
big = torch.randn(1024, 1024, device=dev, dtype=torch.bfloat16)
w = torch.randn(1024, 1024, device=dev, dtype=torch.bfloat16)

try_capture("triton kernel x3", lambda: _add1[(4,)](x, 4096))
try_capture("mm x3", lambda: torch.mm(big, w))
try_capture("torch ops mix", lambda: (big * 2.0 + 1.0).sum())

# MCCL all_reduce
if torch.distributed.is_available():
    import os

    ws = int(os.environ.get("WORLD_SIZE", "1"))
    print(f"world_size={ws}", flush=True)
    if ws > 1:
        try_capture("all_reduce x3", lambda: torch.distributed.all_reduce(big))
