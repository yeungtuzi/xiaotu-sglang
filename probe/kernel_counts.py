"""按次数排序 kernel，用于确定"削减 kernel 数量"的优先目标。"""
import glob
import gzip
import json
import os
from collections import Counter

p = sorted(glob.glob("/home/mccuseradmin/s5000/tmp/prof_step*.json.gz"), key=os.path.getmtime)[-1]
print("trace:", os.path.basename(p))
ev = json.load(gzip.open(p, "rt")).get("traceEvents", [])
cnt = Counter()
dur = Counter()
for e in ev:
    if e.get("cat") != "kernel":
        continue
    n = e.get("name", "")[:56]
    cnt[n] += 1
    dur[n] += e.get("dur", 0) or 0
print(f"total kernels={sum(cnt.values())}")
for n, k in cnt.most_common(18):
    print(f"  {k:5d}  {dur[n]/1000:7.2f} ms  {n}")
