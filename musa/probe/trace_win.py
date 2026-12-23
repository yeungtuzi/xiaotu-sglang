"""按时间窗口统计 kernel：用于只看 decode 稳态（trace 里 prefill+decode 混在一起）。"""
import gzip, json, sys, collections
path = sys.argv[1]
frac0, frac1 = float(sys.argv[2]), float(sys.argv[3])
with gzip.open(path, "rt") as f:
    data = json.load(f)
ev = [e for e in data["traceEvents"] if e.get("ph") == "X" and e.get("cat") == "kernel"]
t0 = min(e["ts"] for e in ev); t1 = max(e["ts"] + e.get("dur", 0) for e in ev)
a, b = t0 + (t1 - t0) * frac0, t0 + (t1 - t0) * frac1
sel = [e for e in ev if e["ts"] >= a and e["ts"] + e.get("dur", 0) <= b]
tot = collections.Counter(); cnt = collections.Counter()
for e in sel:
    tot[e["name"]] += e.get("dur", 0); cnt[e["name"]] += 1
span = (b - a) / 1e6
print(f"窗口 {span:.2f} s（trace 总 {((t1-t0)/1e6):.1f} s），kernel 总 {sum(tot.values())/1e6:.2f} s", flush=True)
for k, v in tot.most_common(12):
    print(f"{v/1e3:8.1f} ms  n={cnt[k]:5d}  avg={v/cnt[k]:7.1f} µs  {100*v/sum(tot.values()):5.1f}%  {k[:58]}", flush=True)
