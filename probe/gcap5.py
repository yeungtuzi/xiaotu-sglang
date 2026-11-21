import torch
d = "musa:0"
def t(name, fn, warm):
    for _ in range(3): fn()
    warm()
    torch.musa.synchronize()
    try:
        g = torch.musa.MUSAGraph()
        with torch.musa.graph(g):
            fn()
        torch.musa.synchronize(); g.replay(); torch.musa.synchronize()
        print(f"{name}: OK", flush=True)
    except Exception as e:
        print(f"{name}: FAIL {type(e).__name__} {str(e)[:80]}", flush=True)

# 1) 先用同尺寸反复分配释放，让分配器缓存里有可用块
def warm_pool():
    for _ in range(20):
        z = torch.empty(4096, device=d); del z
    for _ in range(20):
        z = torch.randn(512, 512, device=d); del z
t("alloc_cached_elem", lambda: torch.empty(4096, device=d), warm_pool)
t("elem_add_after_pool", lambda: torch.randn(4096, device=d) + 1.0, warm_pool)
t("mm_after_pool", lambda: torch.mm(torch.randn(512, 512, device=d), torch.randn(512, 512, device=d)), warm_pool)
