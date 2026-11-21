"""看 KernelFill kernel 的耗时分布与 grid 配置。"""
import glob
import gzip
import json
import os
import sys
from collections import Counter

pat = sys.argv[1] if len(sys.argv) > 1 else "/home/mccuseradmin/s5000/tmp/prof_step*.json.gz"
path = sorted(glob.glob(pat), key=os.path.getmtime)[-1]
print("trace:", path)
with gzip.open(path, "rt") as f:
    data = json.load(f)
ev = data.get("traceEvents") or data.get("events") or []
fills = [e for e in ev if e.get("cat") == "kernel" and "KernelFill<int" in e.get("name", "")]
print("KernelFill<int> count:", len(fills))
durs = sorted((e.get("dur", 0) or 0) for e in fills)
if durs:
    n = len(durs)
    print(f"dur us: min={durs[0]:.0f} p50={durs[n//2]:.0f} p90={durs[int(n*0.9)]:.0f} max={durs[-1]:.0f} sum={sum(durs)/1000:.0f} ms")
grids = Counter()
for e in fills:
    a = e.get("args") or {}
    grids[(tuple(a.get("grid", [])), tuple(a.get("block", [])))] += 1
print("top grids:")
for g, c in grids.most_common(5):
    print("   ", g, "x", c)
# 相关性：看这些 fill 前后的 kernel 名字（取样 3 个）
idx = {id(e): i for i, e in enumerate(ev)}
sample = fills[:3] + fills[-3:]
for e in sample:
    i = idx[id(e)]
    prev = next((x.get("name", "")[:50] for x in reversed(ev[:i]) if x.get("cat") == "kernel"), "")
    nxt = next((x.get("name", "")[:50] for x in ev[i+1:] if x.get("cat") == "kernel"), "")
    print(f"  dur={e.get('dur',0):.0f}us grid={(e.get('args') or {}).get('grid')} prev={prev} next={nxt}")
