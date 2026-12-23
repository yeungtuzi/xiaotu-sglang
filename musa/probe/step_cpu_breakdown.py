"""在 step[DECODE ...] 注解区间内聚合 CPU op（找主机侧瓶颈）。"""
import glob
import gzip
import json
import os
import sys
from collections import defaultdict

pat = sys.argv[1] if len(sys.argv) > 1 else "/home/mccuseradmin/s5000/tmp/prof_step*.json.gz"
path = sorted(glob.glob(pat), key=os.path.getmtime)[-1]
with gzip.open(path, "rt") as f:
    data = json.load(f)
ev = data.get("traceEvents") or data.get("events") or []

steps = [e for e in ev if e.get("cat") == "user_annotation" and "step[DECODE" in e.get("name", "")]
if not steps:
    print("no step[DECODE] annotation")
    raise SystemExit
steps.sort(key=lambda e: e["ts"])
print("decode steps:", [s["name"] for s in steps])
s0 = steps[0]
t0, t1 = s0["ts"], s0["ts"] + (s0.get("dur", 0) or 0)
print(f"window {s0['name']} dur={t1-t0:.0f}us")

agg = defaultdict(lambda: [0, 0.0])
for e in ev:
    if e.get("cat") != "cpu_op":
        continue
    ts = e.get("ts", 0)
    if not (t0 <= ts <= t1):
        continue
    n = e.get("name", "")
    agg[n][0] += 1
    agg[n][1] += e.get("dur", 0) or 0
total = sum(v[1] for v in agg.values()) / 1000.0
print(f"cpu_op total(self-ish)={total:.1f} ms across {sum(v[0] for v in agg.values())} ops")
for n, (c, d) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:18]:
    print(f"  {d/1000:8.2f} ms {c:6d}x  {n[:70]}")
