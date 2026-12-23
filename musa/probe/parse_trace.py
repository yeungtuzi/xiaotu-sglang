"""汇总 torch profiler trace 中 kernel 事件的耗时分布（top N）。"""
import collections
import glob
import gzip
import json
import sys

pat = sys.argv[1] if len(sys.argv) > 1 else "/home/mccuseradmin/s5000/tmp/prof/*TP-0*.json.gz"
files = sorted(glob.glob(pat))
if not files:
    raise SystemExit(f"no trace: {pat}")
path = files[-1]
with gzip.open(path) as f:
    data = json.load(f)
ev = data.get("traceEvents") or data.get("events") or []
agg = collections.Counter()
cnt = collections.Counter()
for e in ev:
    if e.get("ph") == "X" and e.get("cat") in ("kernel", "Kernel", "gpu_op"):
        name = (e.get("name") or "?")[:70]
        d = float(e.get("dur") or 0.0)
        agg[name] += d
        cnt[name] += 1
total = sum(agg.values())
print(f"file={path.split('/')[-1]} kernels={sum(cnt.values())} total_ms={total/1000:.1f}")
for name, dur in agg.most_common(15):
    print(f"{dur/1000:9.3f} ms  {cnt[name]:6d}x  {name}")
