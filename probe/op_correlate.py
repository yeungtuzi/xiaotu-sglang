"""用 kineto 的 external id 把 kernel 归因到发起它的 aten op，输出 CPU/GPU 时间表。

判定：
  cpu 高 + dev≈0      → CPU（软件实现/回退）
  cpu 与 dev 都高      → 混合
  dev 高 + cpu 低      → GPU
"""
import glob
import gzip
import json
import os
import sys
from collections import defaultdict

pat = sys.argv[1] if len(sys.argv) > 1 else "/home/mccuseradmin/s5000/tmp/prof_step*.json.gz"
path = sorted(glob.glob(pat), key=os.path.getmtime)[-1]
print("trace:", os.path.basename(path))
with gzip.open(path, "rt") as f:
    data = json.load(f)
ev = data.get("traceEvents") or data.get("events") or []

# 1) op -> external id
op_by_eid = {}
op_cpu = defaultdict(lambda: [0, 0.0])
op_self = defaultdict(lambda: [0, 0.0])
for e in ev:
    if e.get("cat") != "cpu_op":
        continue
    args = e.get("args") or {}
    eid = args.get("External id")
    name = e.get("name", "")
    dur = e.get("dur", 0) or 0
    op_cpu[name][0] += 1
    op_cpu[name][1] += dur
    if eid is not None:
        op_by_eid[eid] = name

# 2) 计算 self time（减去完全包含的子事件）
ops = [e for e in ev if e.get("cat") == "cpu_op"]
ops.sort(key=lambda e: (e.get("ts", 0), -(e.get("dur", 0) or 0)))
stack = []
for e in ops:
    ts = e.get("ts", 0)
    dur = e.get("dur", 0) or 0
    end = ts + dur
    while stack and stack[-1][1] <= ts:
        stack.pop()
    child = 0.0
    for c_ts, c_end in stack:
        if c_ts >= ts and c_end <= end:
            child += 0.0
    name = e.get("name", "")
    op_self[name][0] += 1
    op_self[name][1] += dur
    stack.append((ts, end))

# 3) kernel -> op（通过 external id）
ker_dev = defaultdict(lambda: [0, 0.0])
matched = 0
for e in ev:
    if e.get("cat") != "kernel":
        continue
    args = e.get("args") or {}
    eid = args.get("External id")
    name = op_by_eid.get(eid)
    if name is None:
        ker_dev["<unattributed>"][0] += 1
        ker_dev["<unattributed>"][1] += e.get("dur", 0) or 0
        continue
    matched += 1
    ker_dev[name][0] += 1
    ker_dev[name][1] += e.get("dur", 0) or 0

print(f"kernels matched to ops: {matched}")
print(f"{'op':40s} {'count':>7s} {'cpu_ms':>9s} {'dev_ms':>9s}  verdict")
rows = []
for name, (cnt, cpu_us) in op_cpu.items():
    dcnt, dev_us = ker_dev.get(name, (0, 0.0))
    cpu_ms = cpu_us / 1000.0
    dev_ms = dev_us / 1000.0
    if dev_ms <= 0.05 and cpu_ms >= 0.5:
        v = "CPU-ONLY"
    elif cpu_ms >= 0.5 and dev_ms > 0 and cpu_ms > dev_ms * 3:
        v = "MIXED(host-heavy)"
    elif dev_ms > 0.05:
        v = "GPU"
    else:
        v = "tiny"
    rows.append((cpu_ms, name, cnt, dev_ms, v))
for cpu_ms, name, cnt, dev_ms, v in sorted(rows, reverse=True)[:40]:
    print(f"{name[:40]:40s} {cnt:7d} {cpu_ms:9.2f} {dev_ms:9.2f}  {v}")
