"""统计 trace 里的主机↔设备拷贝事件（方向/次数/字节）。"""
import glob
import gzip
import json
import os
from collections import defaultdict

path = sorted(glob.glob("/home/mccuseradmin/s5000/tmp/prof_step*.json.gz"), key=os.path.getmtime)[-1]
print("trace:", os.path.basename(path))
with gzip.open(path, "rt") as f:
    data = json.load(f)
ev = data.get("traceEvents") or data.get("events") or []
cat = defaultdict(lambda: [0, 0.0, 0])
for e in ev:
    c = e.get("cat", "")
    if "memcpy" not in c.lower() and "Memcpy" not in e.get("name", ""):
        continue
    name = e.get("name", "")
    dur = e.get("dur", 0) or 0
    args = e.get("args") or {}
    nbytes = args.get("bytes") or args.get("Bytes") or 0
    cat[(c, name)][0] += 1
    cat[(c, name)][1] += dur
    cat[(c, name)][2] += int(nbytes)
for (c, n), (cnt, dur, nb) in sorted(cat.items(), key=lambda kv: -kv[1][1])[:12]:
    print(f"  {dur/1000:8.2f} ms {cnt:6d}x {nb/1e6:9.2f} MB  cat={c[:18]:18s} {n[:44]}")
if not cat:
    print("  (no memcpy events)")
