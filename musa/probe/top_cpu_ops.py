"""按总耗时列出 CPU op（含 input shapes），找大 fill 的调用者。"""
import glob
import gzip
import json
import os
import sys
from collections import defaultdict

pat = sys.argv[1] if len(sys.argv) > 1 else "/home/mccuseradmin/s5000/tmp/prof_step*.json.gz"
path = sorted(glob.glob(pat), key=os.path.getmtime)[-1]
print("trace:", path)
with gzip.open(path, "rt") as f:
    data = json.load(f)
ev = data.get("traceEvents") or data.get("events") or []
agg = defaultdict(lambda: [0, 0.0, ""])
for e in ev:
    if e.get("cat") not in ("cpu_op", "user_annotation", "python_function"):
        continue
    n = e.get("name", "")
    if n.startswith("scheduler."):
        continue
    a = agg[n]
    a[0] += 1
    a[1] += (e.get("dur", 0) or 0) / 1000.0
    if not a[2]:
        args = e.get("args") or {}
        a[2] = str(args.get("Input Dims") or "")[:80]
for n, (c, d, sh) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:20]:
    print(f"  {d:9.1f} ms {c:7d}x  {n[:46]:46s} {sh}")
