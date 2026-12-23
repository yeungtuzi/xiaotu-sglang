"""在 chrome trace 中找 zeros/fill_/zero_/empty 相关 CPU op 及其输入形状。"""
import glob
import gzip
import json
import os
import sys
from collections import defaultdict

pat = sys.argv[1] if len(sys.argv) > 1 else "/home/mccuseradmin/s5000/tmp/prof_step*.json.gz"
paths = sorted(glob.glob(pat), key=os.path.getmtime)
path = paths[-1]
print("trace:", path)
with gzip.open(path, "rt") as f:
    data = json.load(f)
ev = data.get("traceEvents") or data.get("events") or []

KEYS = ("zeros", "fill_", "zero_", "new_zeros", "empty")
agg = defaultdict(lambda: [0, 0.0, ""])
for e in ev:
    if e.get("cat") not in ("cpu_op", "user_annotation", "python_function"):
        continue
    n = e.get("name", "")
    if not any(k in n for k in KEYS):
        continue
    args = e.get("args") or {}
    shapes = args.get("Input Dims") or args.get("Concrete Inputs") or ""
    a = agg[n]
    a[0] += 1
    a[1] += (e.get("dur", 0) or 0) / 1000.0
    if shapes and not a[2]:
        a[2] = str(shapes)[:90]
for n, (c, d, sh) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:14]:
    print(f"  {c:7d}x {d:9.1f} ms  {n[:60]:60s} {sh}")

# 同时统计 kernel 侧 fill 的总量与平均
kf = defaultdict(lambda: [0, 0.0])
for e in ev:
    if e.get("cat") == "kernel" and ("Fill" in e.get("name", "") or "fill" in e.get("name", "")):
        k = kf[e["name"][:70]]
        k[0] += 1
        k[1] += (e.get("dur", 0) or 0) / 1000.0
print("  --- fill kernels ---")
for n, (c, d) in sorted(kf.items(), key=lambda kv: -kv[1][1])[:6]:
    print(f"  {c:7d}x {d:9.1f} ms  {n}")
