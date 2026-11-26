"""验证 store_v4_fast 与 store_v4 在**真实 bf16 输入**下逐字节一致，并计时。"""
import os, sys, time, torch
sys.path.insert(0, "/h/sglang-qsa/python")
from sglang.kernels.ops.kvcache.qfnmx_store_v4 import store_v4, TOKEN_BYTES, SCALE_DIM
from sglang.kernels.ops.kvcache.qfnmx_store_fused import store_v4_fast

dev = "musa"
torch.manual_seed(0)
T = int(os.environ.get("T", "1"))
page, nblk = 256, 16
src = torch.randn(T, 512, dtype=torch.bfloat16, device=dev)
loc = (torch.arange(T, dtype=torch.int32, device=dev) * 5) % (nblk * page)

def bases(loc, cache, layout="legacy"):
    idx = loc.to(torch.int64); bb = (idx // page) * cache.stride(0); pos = idx % page
    db = bb + pos * TOKEN_BYTES
    sb = (bb + page * TOKEN_BYTES + pos * SCALE_DIM) if layout == "block" else (db + TOKEN_BYTES)
    return db, sb

c1 = torch.zeros(nblk, page * 584, dtype=torch.uint8, device=dev)
c2 = torch.zeros_like(c1)
store_v4(src, c1, loc, page)
store_v4_fast(src, c2, loc, page)
torch.musa.synchronize()
print("identical:", bool((c1 == c2).all()), "diff bytes:", int((c1 != c2).sum()))

def bench(name, fn, n=50):
    for _ in range(5): fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(n): fn()
    torch.musa.synchronize()
    print(f"{name:16s} {(time.perf_counter()-t0)/n*1000:7.3f} ms")

bench("store_v4", lambda: store_v4(src, c1, loc, page))
bench("store_v4_fast", lambda: store_v4_fast(src, c2, loc, page))
