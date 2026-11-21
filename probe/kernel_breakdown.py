"""单步 trace：剔除 MCCL 后的 kernel 排行 + 小 kernel 尾巴占比。"""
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
ker = [(e.get("name", ""), e.get("dur", 0) or 0) for e in ev if e.get("cat") == "kernel"]

total = sum(d for _, d in ker) / 1000.0
non_mccl = [(n, d) for n, d in ker if "mccl" not in n.lower()]
nm_total = sum(d for _, d in non_mccl) / 1000.0

print(f"kernels={len(ker)} total={total:.1f} ms  non-MCCL={nm_total:.1f} ms ({len(non_mccl)} kernels)")

agg = defaultdict(lambda: [0, 0.0])
for n, d in non_mccl:
    key = n.split("(")[0][:78]
    agg[key][0] += 1
    agg[key][1] += d
print("--- top 14 (non-MCCL) ---")
for k, (c, d) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:14]:
    print(f"  {d/1000:8.2f} ms {c:6d}x  {k}")

tiny = [(n, d) for n, d in non_mccl if d < 50]
print(
    f"--- tail: {len(tiny)} kernels <50us, sum={sum(d for _,d in tiny)/1000:.2f} ms "
    f"({sum(d for _,d in tiny)/1000/nm_total*100:.0f}% of non-MCCL)"
)
mid = [(n, d) for n, d in non_mccl if 50 <= d < 500]
print(
    f"--- mid: {len(mid)} kernels 50-500us, sum={sum(d for _,d in mid)/1000:.2f} ms "
    f"({sum(d for _,d in mid)/1000/nm_total*100:.0f}%)"
)
