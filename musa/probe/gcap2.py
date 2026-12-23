import sys, torch
case = sys.argv[1]
d = "musa:0"
a = torch.randn(512, 512, device=d, dtype=torch.bfloat16)
b = torch.randn(512, 512, device=d, dtype=torch.bfloat16)
x = torch.randn(4096, device=d)
def cap(name, fn, pool=None):
    for _ in range(3): fn()
    torch.musa.synchronize()
    try:
        g = torch.musa.MUSAGraph()
        if pool is None:
            ctx = torch.musa.graph(g)
        else:
            ctx = torch.musa.graph(g, pool=pool)
        with ctx:
            r = fn()
        torch.musa.synchronize(); g.replay(); torch.musa.synchronize()
        print(f"{name}: OK", flush=True)
    except Exception as e:
        print(f"{name}: FAIL {type(e).__name__} {str(e)[:90]}", flush=True)

if case == "alloc_elem":
    cap("elem_with_alloc", lambda: x + 1.0)
elif case == "alloc_elem_pool":
    pool = torch.musa.graph_pool_handle() if hasattr(torch.musa, "graph_pool_handle") else None
    print("pool handle:", pool is not None, flush=True)
    if pool is None:
        print("no graph_pool_handle on torch.musa", flush=True); raise SystemExit
    cap("elem_with_alloc_pool", lambda: x + 1.0, pool)
elif case == "alloc_mm_pool":
    pool = torch.musa.graph_pool_handle()
    cap("mm_with_alloc_pool", lambda: torch.mm(a, b), pool)
elif case == "mm_out":
    o = torch.empty(512, 512, device=d, dtype=torch.bfloat16)
    cap("mm_with_out", lambda: torch.mm(a, b, out=o))
elif case == "linear_out":
    w = torch.randn(1024, 512, device=d, dtype=torch.bfloat16)
    h = torch.randn(4, 512, device=d, dtype=torch.bfloat16)
    o = torch.empty(4, 1024, device=d, dtype=torch.bfloat16)
    cap("linear_no_out", lambda: torch.nn.functional.linear(h, w))
