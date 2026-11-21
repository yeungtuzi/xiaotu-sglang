"""比较最后两次 EXTEND(rows=同值) 的逐层 rowabs 差。"""
import json

recs = [json.loads(L) for L in open("/home/mccuseradmin/s5000/probe/row_probe.jsonl")]
fwd = []
for r in recs:
    key = (r["mode"], r["rows"])
    if fwd and fwd[-1]["key"] == key:
        fwd[-1]["layers"][r["layer"]] = r["rowabs"]
    else:
        fwd.append({"key": key, "layers": {r["layer"]: r["rowabs"]}})
exts = [f for f in fwd if f["key"][0].endswith("EXTEND") and f["key"][1] > 10]
print(f"共 {len(exts)} 个大 EXTEND")
if len(exts) >= 2:
    a, b = exts[-2], exts[-1]
    print(f"比较 #{len(exts)-2}(rows={a['key'][1]}) vs #{len(exts)-1}(rows={b['key'][1]})")
    for layer in sorted(a["layers"]):
        if layer not in b["layers"]:
            continue
        ra, rb = a["layers"][layer], b["layers"][layer]
        diffs = [abs(x - y) for x, y in zip(ra, rb)]
        print(f"  layer={layer:2d} 最大差={max(diffs):.3e} 相对={max(diffs)/max(ra):.3e}")
