"""从已有 prefill trace 里找出 attention 相关 kernel 名称与耗时。"""
import collections
import gzip
import json

P = "/home/mccuseradmin/s5000/probe/traces/prefill_real_15175tok.json.gz"
d = json.load(gzip.open(P))
ev = d.get("traceEvents", d if isinstance(d, list) else [])
cnt = collections.Counter()
tot = collections.Counter()
for e in ev:
    if e.get("ph") != "X":
        continue
    n = e.get("name", "")
    low = n.lower()
    if any(k in low for k in ("attn", "qsa", "sparse", "flash", "softmax", "indexer", "topk")):
        cnt[n] += 1
        tot[n] += e.get("dur", 0)
print(f"事件总数(ph=X)={sum(1 for e in ev if e.get('ph') == 'X')}")
for n, c in cnt.most_common(18):
    print(f"  {c:5d}× {tot[n] / 1000:8.1f} ms  {n[:90]}")
