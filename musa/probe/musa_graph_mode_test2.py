"""每模式独立子进程，避免上下文污染。"""
import subprocess, sys

CHILD = r'''
import sys, torchada, torch
mode = sys.argv[1]; use_alloc = sys.argv[2] == "1"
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
        if use_alloc:
            z = torch.empty(64, device="musa"); torch.add(out, z, out=out)
    g.replay(); torch.musa.synchronize()
    print("OK")
except Exception as e:
    print("FAIL", type(e).__name__, str(e)[:60])
'''

py = sys.executable
for mode in ["global", "relaxed", "thread_local"]:
    for alloc in ["0", "1"]:
        r = subprocess.run([py, "-c", CHILD, mode, alloc], capture_output=True, text=True, timeout=180)
        out = (r.stdout.strip().splitlines() or ["<no output>"])[-1]
        print(f"[ISO] mode={mode} alloc={alloc} -> {out[:80]}")
