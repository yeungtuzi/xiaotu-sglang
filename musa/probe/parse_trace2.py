"""解析 chrome trace：GPU kernel 聚合 + CPU op 聚合（含 input shapes）。"""
import glob
import gzip
import json
import sys
from collections import defaultdict

pat = sys.argv[1] if len(sys.argv) > 1 else "/home/mccuseradmin/s5000/tmp/prof_step*.json.gz"
paths = sorted(glob.glob(pat))
if not paths:
    raise SystemExit(f"no trace matching {pat}")

for path in paths[:2]:
    with gzip.open(path, "rt") as f:
        data = json.load(f)
    ev = data.get("traceEvents") or data.get("events") or []
    ker = defaultdict(lambda: [0, 0.0])
    cpu = defaultdict(lambda: [0, 0.0, ""])
    for e in ev:
        cat = e.get("cat", "")
        name = e.get("name", "")
        dur = e.get("dur", 0) or 0
        if cat == "kernel":
            k = ker[name]
            k[0] += 1
            k[1] += dur
        elif cat in ("cpu_op", "python_function", "user_annotation"):
            args = e.get("args") or {}
            shapes = args.get("Input Dims") or args.get("Concrete Inputs") or ""
            c = cpu[name]
            c[0] += 1
            c[1] += dur
            if shapes and not c[2]:
                c[2] = str(shapes)[:70]
    tot = sum(v[1] for v in ker.values()) / 1000.0
    print(f"\n=== {path.split('/')[-1]}  kernels_total_ms={tot:.1f}")
    for name, (cnt, dur) in sorted(ker.items(), key=lambda kv: -kv[1][1])[:12]:
        print(f"  {dur/1000:9.1f} ms {cnt:6d}x  {name[:96]}")
    print("  --- CPU ops (by count) ---")
    for name, (cnt, dur, shape) in sorted(cpu.items(), key=lambda kv: -kv[1][0])[:14]:
        print(f"  {cnt:6d}x {dur/1000:8.1f} ms  {name[:44]:44s} {shape}")
