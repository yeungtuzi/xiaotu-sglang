#!/usr/bin/env python3
"""分析 chrome trace：找 kernel 之间的空隙，按"前一个 kernel"聚合，定位等待来源。"""
import collections
import json
import sys

path = sys.argv[1]
with open(path) as f:
    tr = json.load(f)

kernels = []
for e in tr.get("traceEvents", []):
    if e.get("ph") != "X":
        continue
    cat = e.get("cat", "")
    if cat not in ("kernel", "Kernel", "gpu_op", "MUSA"):
        continue
    dur = e.get("dur", 0) or 0
    if dur <= 0:
        continue
    kernels.append((e["ts"], dur, e.get("name", "?"), cat, e.get("tid", 0)))

if not kernels:
    # 退化：部分 profiler 把 kernel 放在 "stream" 类别
    for e in tr.get("traceEvents", []):
        if e.get("ph") == "X" and "kernel" in str(e.get("cat", "")).lower():
            kernels.append((e["ts"], e.get("dur", 0) or 0, e.get("name", "?"), "k", e.get("tid", 0)))

kernels.sort()
print(f"kernels={len(kernels)} span={kernels[-1][0]+kernels[-1][1]-kernels[0][0]:.0f}us")

gaps = collections.defaultdict(lambda: [0.0, 0])   # prev_name -> [total_gap_us, count]
big = []
for (ts0, d0, n0, _c0, _t0), (ts1, d1, n1, _c1, _t1) in zip(kernels, kernels[1:]):
    gap = ts1 - (ts0 + d0)
    if gap <= 0:
        continue
    gaps[n0][0] += gap
    gaps[n0][1] += 1
    if gap > 200:
        big.append((gap, n0, n1))

total_gap = sum(v[0] for v in gaps.values())
print(f"总空隙 {total_gap/1000:.2f} ms（>=1us 的间隙累计）")
print("\n按'前一个 kernel'聚合（top 15）:")
for name, (g, c) in sorted(gaps.items(), key=lambda kv: -kv[1][0])[:15]:
    print(f"  {g/1000:7.2f} ms  n={c:<5d} avg={g/c:7.1f}us  after {name[:60]}")

big.sort(reverse=True)
print("\n单次 >200us 的大空隙（top 15）:")
for g, a, b in big[:15]:
    print(f"  {g/1000:7.2f} ms  {a[:44]} -> {b[:44]}")
