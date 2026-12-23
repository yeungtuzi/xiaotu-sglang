"""按 forward 分组，比较 prefill(N+1) 末行 vs decode(位置 N)，并验证对齐。"""
import json

P = "/home/mccuseradmin/s5000/probe/row_probe.jsonl"
recs = [json.loads(L) for L in open(P)]
# 按 (mode, rows) 连续段切成 forward
fwd = []
for r in recs:
    key = (r["mode"], r["rows"])
    if fwd and fwd[-1]["key"] == key:
        fwd[-1]["layers"][r["layer"]] = r["rowabs"]
    else:
        fwd.append({"key": key, "layers": {r["layer"]: r["rowabs"]}})
print(f"记录 {len(recs)} 条, 切成 {len(fwd)} 个 forward")
for i, f in enumerate(fwd):
    print(f"  #{i}: mode={f['key'][0]} rows={f['key'][1]} layers={sorted(f['layers'])}")

# 找最后一个 EXTEND(rows=N+1) 之后紧跟的 DECODE
idx_ext = [i for i, f in enumerate(fwd) if f["key"][0].endswith("EXTEND")]
if not idx_ext:
    print("没有 EXTEND"); raise SystemExit
a = None
for i in reversed(idx_ext):
    nxt = [j for j in range(i + 1, min(i + 3, len(fwd))) if fwd[j]["key"][0].endswith("DECODE")]
    if nxt:
        a, b = i, nxt[0]
        break
if a is None:
    print("找不到配对的 EXTEND+DECODE"); raise SystemExit
A, B = fwd[a], fwd[b]
print(f"\nA=#{a} EXTEND rows={A['key'][1]}  B=#{b} DECODE rows={B['key'][1]}")
for layer in sorted(A["layers"]):
    ra = A["layers"][layer]
    rb = B["layers"].get(layer)
    if rb is None:
        continue
    print(f"layer={layer:2d}  A末行={ra[-1]:.4e}  B={rb[0]:.4e}  "
          f"比值={rb[0] / ra[-1] if ra[-1] else float('nan'):.3f}")
# 对齐验证：比较 A 的前 N 行与最近的 EXTEND(rows=N)
ext_n = [f for f in fwd if f["key"][0].endswith("EXTEND") and f["key"][1] == A["key"][1] - 1]
if ext_n:
    E = ext_n[-1]
    for layer in sorted(A["layers"])[:2]:
        if layer in E["layers"]:
            ra = A["layers"][layer][: len(E["layers"][layer])]
            re = E["layers"][layer]
            d = max(abs(x - y) for x, y in zip(ra, re))
            print(f"对齐检查 layer={layer}: 前 {len(re)} 行最大差 = {d:.3e}")
