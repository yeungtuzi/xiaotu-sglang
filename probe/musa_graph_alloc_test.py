"""判别：MUSA 图捕获期间能否分配（带 pool）。每步独立 try，打印标记。"""
import torchada, torch

dev = "musa"
res = {}
x = torch.randn(1024, device=dev)
pool = torch.musa.graph_pool_handle()
s = torch.musa.Stream()
s.wait_stream(torch.musa.current_stream())
with torch.musa.stream(s):
    for _ in range(3):
        y = x * 2
torch.musa.current_stream().wait_stream(s)
torch.musa.synchronize()

# A: 捕获区内分配
try:
    g = torch.musa.MUSAGraph()
    with torch.musa.graph(g, pool=pool):
        y = x * 2
        z = torch.empty(64, device=dev)
        y2 = y + z
    res["A_capture_with_alloc"] = "OK"
except Exception as e:
    res["A_capture_with_alloc"] = f"FAIL {type(e).__name__}: {str(e)[:90]}"

# B: 捕获区只有算子
try:
    g2 = torch.musa.MUSAGraph()
    with torch.musa.graph(g2, pool=pool):
        y3 = x * 3
    g2.replay()
    res["B_capture_no_alloc"] = "OK"
except Exception as e:
    res["B_capture_no_alloc"] = f"FAIL {type(e).__name__}: {str(e)[:90]}"

for k, v in res.items():
    print(f"[TEST] {k} = {v}")
