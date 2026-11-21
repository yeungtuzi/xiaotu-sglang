"""按 GPU kernel 事件统计 prefill 的 kernel 耗时（Top 22）。"""
import collections
import gzip
import json

P = "/home/mccuseradmin/s5000/probe/traces/prefill_real_15175tok.json.gz"
d = json.load(gzip.open(P))
ev = d.get("traceEvents", [])
cnt = collections.Counter()
tot = collections.Counter()
for e in ev:
    if e.get("cat") != "kernel":
        continue
    n = e.get("name", "")[:100]
    cnt[n] += 1
    tot[n] += e.get("dur", 0)
print(f"kernel 事件数={sum(cnt.values())}")
for n, c in tot.most_common(22):
    print(f"  {tot[n]/1000:9.1f} ms  {cnt[n]:5d}×  {n}")
