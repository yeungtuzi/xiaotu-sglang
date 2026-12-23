import sys, torch
case = sys.argv[1]
d = "musa:0"
if case == "alloc_small":
    try:
        g = torch.musa.MUSAGraph()
        with torch.musa.graph(g):
            t = torch.empty(4, device=d)
        print("alloc_small: OK", flush=True)
    except Exception as e:
        print(f"alloc_small: FAIL {type(e).__name__} {str(e)[:90]}", flush=True)
elif case == "clone":
    x = torch.randn(64, device=d); y = torch.empty_like(x)
    try:
        g = torch.musa.MUSAGraph()
        with torch.musa.graph(g):
            y.copy_(x)  # 无分配
        print("copy_prealloc: OK", flush=True)
    except Exception as e:
        print(f"copy_prealloc: FAIL {type(e).__name__} {str(e)[:90]}", flush=True)
elif case == "torchada_env":
    import torchada, inspect, os
    src = inspect.getsourcefile(torchada)
    print("torchada:", src, flush=True)
    import subprocess
    r = subprocess.run(["grep", "-rEho", "TORCHADA_[A-Z_]+", os.path.dirname(src)], capture_output=True, text=True)
    print("envs:", sorted(set(r.stdout.split()))[:20], flush=True)
