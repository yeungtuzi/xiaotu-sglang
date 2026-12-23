"""确认：relaxed 模式下捕获期分配是否可用（子进程隔离）。"""
import subprocess, sys

CHILD = r'''
import sys, torchada, torch
mode = sys.argv[1]
x = torch.randn(1024, device="musa"); out = torch.empty_like(x)
pool = torch.musa.graph_pool_handle()
s = torch.musa.Stream(); s.wait_stream(torch.musa.current_stream())
with torch.musa.stream(s):
    for _ in range(3): torch.mul(x, 2.0, out=out)
torch.musa.current_stream().wait_stream(s); torch.musa.synchronize()
try:
    g = torch.musa.MUSAGraph()
    with torch.musa.graph(g, pool=pool, capture_error_mode=mode):
        torch.mul(x, 2.0, out=out)
        z = torch.empty(1024, device="musa")   # 同形状
        z.copy_(out)
        torch.add(out, z, out=out)
    g.replay(); torch.musa.synchronize()
    print("OK", float(out[0]))
except Exception as e:
    print("FAIL", type(e).__name__, str(e)[:60])
'''

py = sys.executable
for mode in ["global", "relaxed"]:
    r = subprocess.run([py, "-c", CHILD, mode], capture_output=True, text=True, timeout=180)
    out = (r.stdout.strip().splitlines() or ["<no output>"])[-1]
    print(f"[RELAX] mode={mode} -> {out[:90]}")
