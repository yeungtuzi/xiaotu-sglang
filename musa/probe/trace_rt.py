"""统计 decode 窗口内的 runtime 调用（同步、集合通信、拷贝）与 kernel 空隙。"""
import gzip, json, sys, collections
path, f0, f1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
with gzip.open(path, "rt") as f:
    data = json.load(f)
ev = data["traceEvents"]
ker = [e for e in ev if e.get("ph") == "X" and e.get("cat") == "kernel"]
t0 = min(e["ts"] for e in ker); t1 = max(e["ts"] + e.get("dur", 0) for e in ker)
a, b = t0 + (t1 - t0) * f0, t0 + (t1 - t0) * f1
sel = [e for e in ev if e.get("ph") == "X" and a <= e.get("ts", -1) < b]
rt = collections.Counter(); rtn = collections.Counter()
for e in sel:
    c = e.get("cat", "")
    if c in ("runtime", "musa_runtime", "cuda_runtime", "gpu_user_annotation", "driver"):
        rt[e["name"]] += e.get("dur", 0); rtn[e["name"]] += 1
span = (b - a) / 1e6
kern_ms = sum(e.get("dur", 0) for e in sel if e.get("cat") == "kernel") / 1e3
print(f"窗口 {span:.2f}s  kernel {kern_ms:.0f} ms  空闲 {100*(1-kern_ms/(span*1e3)):.0f}%", flush=True)
for k, v in list(rt.most_common(12)):
    print(f"{v/1e3:9.1f} ms  n={rtn[k]:6d}  avg={v/max(1,rtn[k]):8.1f} µs  {k[:60]}", flush=True)
# kernel 间空隙统计
inter = sorted((e["ts"], e["ts"] + e.get("dur", 0)) for e in sel if e.get("cat") == "kernel")
gaps = [inter[i+1][0] - inter[i][1] for i in range(len(inter) - 1)]
gaps_ms = [g / 1e3 for g in gaps if g > 0]
if gaps_ms:
    gaps_ms.sort()
    tot = sum(gaps_ms)
    print(f"kernel 间空隙: 总计 {tot:.0f} ms / {len(gaps_ms)} 段, 中位 {gaps_ms[len(gaps_ms)//2]:.2f} ms, "
          f"p90 {gaps_ms[int(len(gaps_ms)*0.9)]:.2f} ms, 最大 {gaps_ms[-1]:.1f} ms", flush=True)
