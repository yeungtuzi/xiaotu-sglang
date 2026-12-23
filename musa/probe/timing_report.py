"""汇总 timing.csv：最近 N 步的逐组件 GPU/主机耗时。"""
import csv
import sys
from collections import defaultdict

path = sys.argv[1] if len(sys.argv) > 1 else "/home/mccuseradmin/s5000/tmp/timing.csv"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 3

rows = list(csv.DictReader(open(path)))
steps = sorted({int(r["step"]) for r in rows})
sel_steps = set(steps[-n:])
agg = defaultdict(lambda: [0, 0.0, 0.0])
for r in rows:
    if int(r["step"]) not in sel_steps:
        continue
    a = agg[r["name"]]
    a[0] += int(r["count"])
    a[1] += float(r["host_ms"])
    a[2] += float(r["gpu_ms"])
print(f"steps {sorted(sel_steps)} (n={len(sel_steps)})")
print(f"{'component':44s} {'per-step calls':>14s} {'gpu ms/step':>12s} {'host ms/step':>13s}")
for name, (cnt, host, gpu) in sorted(agg.items(), key=lambda kv: -kv[1][2]):
    print(f"{name:44s} {cnt/len(sel_steps):14.1f} {gpu/len(sel_steps):12.2f} {host/len(sel_steps):13.2f}")
