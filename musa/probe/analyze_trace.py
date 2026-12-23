"""聚合 torch profiler trace（chrome json.gz）：按 kernel 名统计设备时间。"""
import collections
import gzip
import json
import sys

path = sys.argv[1]
topn = int(sys.argv[2]) if len(sys.argv) > 2 else 30
opener = gzip.open if path.endswith(".gz") else open
with opener(path, "rt", encoding="utf-8", errors="ignore") as f:
    data = json.load(f)
evs = data["traceEvents"] if isinstance(data, dict) else data

agg = collections.defaultdict(lambda: [0, 0.0, 0.0])   # name -> [count, sum_us, max_us]
cat_agg = collections.defaultdict(lambda: [0, 0.0])
total_kernel_us = 0.0
tmin, tmax = None, None
for e in evs:
    cat = e.get("cat", "")
    dur = e.get("dur", 0.0) or 0.0
    if cat in ("kernel", "gpu_op", "Kernel", "gpu_kernel", "gpu_memcpy", "gpu_memset"):
        name = e.get("name", "?")
        rec = agg[name]
        rec[0] += 1
        rec[1] += dur
        rec[2] = max(rec[2], dur)
        cat_agg[cat][0] += 1
        cat_agg[cat][1] += dur
        total_kernel_us += dur
        ts = e.get("ts", 0)
        if tmin is None or ts < tmin:
            tmin = ts
        if tmax is None or ts + dur > tmax:
            tmax = ts + dur

print(f"trace={path}")
print(f"kernel 事件总数={sum(v[0] for v in agg.values())}  设备总时间={total_kernel_us/1000:.1f} ms")
if tmin is not None:
    print(f"时间跨度={ (tmax-tmin)/1000:.1f} ms  (设备占用率={total_kernel_us/max(tmax-tmin,1e-9)*100:.1f}%)")
for c, v in sorted(cat_agg.items(), key=lambda x: -x[1][1]):
    print(f"  [{c}] n={v[0]} {v[1]/1000:9.1f} ms")
print(f"\n{'ms':>10} {'n':>6} {'avg_us':>8} {'max_us':>8}  name")
for name, (n, s, mx) in sorted(agg.items(), key=lambda x: -x[1][1])[:topn]:
    short = name if len(name) <= 78 else name[:75] + "..."
    print(f"{s/1000:10.1f} {n:6d} {s/n:8.1f} {mx:8.1f}  {short}")
