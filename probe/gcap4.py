import os, sys, torch
case = sys.argv[1]
if case == "rotation_off":
    os.environ["TORCHADA_GRAPH_ROTATION"] = "0"
import torchada  # noqa
d = "musa:0"
x = torch.randn(4096, device=d)
a = torch.randn(512, 512, device=d, dtype=torch.bfloat16)
b = torch.randn(512, 512, device=d, dtype=torch.bfloat16)

def cap(name, fn, pool=None):
    for _ in range(3):
        fn()
    torch.musa.synchronize()
    try:
        g = torch.cuda.CUDAGraph()
        ctx = torch.cuda.graph(g) if pool is None else torch.cuda.graph(g, pool=pool)
        with ctx:
            fn()
        torch.musa.synchronize(); g.replay(); torch.musa.synchronize()
        print(f"{name}: OK", flush=True)
    except Exception as e:
        print(f"{name}: FAIL {type(e).__name__} {str(e)[:90]}", flush=True)

print("env rotation:", os.environ.get("TORCHADA_GRAPH_ROTATION"), flush=True)
cap(f"[{case}] elem_alloc_via_torch_cuda", lambda: x + 1.0)
