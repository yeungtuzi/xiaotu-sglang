"""正确配对：A=EXTEND(N+1) 的末行  vs  B=EXTEND(N) 后 DECODE 的首行（同一位置 N）。"""
import json

recs = [json.loads(L) for L in open("/home/mccuseradmin/s5000/probe/row_probe.jsonl")]
fwd = []
for r in recs:
    key = (r["mode"], r["rows"])
    if fwd and fwd[-1]["key"] == key:
        fwd[-1]["layers"][r["layer"]] = r["rowabs"]
    else:
        fwd.append({"key": key, "layers": {r["layer"]: r["rowabs"]}})

# 找 A：EXTEND，且后面紧跟 DECODE，且存在一个 EXTEND(rows=A.rows-1) 更靠前
best = None
for i, f in enumerate(fwd):
    if not f["key"][0].endswith("EXTEND"):
        continue
    n = f["key"][1]
    if i + 1 >= len(fwd) or not fwd[i + 1]["key"][0].endswith("DECODE"):
        continue
    pre = [g for g in fwd[:i] if g["key"][0].endswith("EXTEND") and g["key"][1] == n - 1]
    if pre and len(f["layers"].get(0, [])) == n:
        best = (i, i + 1, fwd.index(pre[-1]))
if best is None:
    print("未找到合适配对"); raise SystemExit
ia, ib, ip = best
A, B, P = fwd[ia], fwd[ib], fwd[ip]
N = A["key"][1] - 1
print(f"A=#{ia} EXTEND rows={A['key'][1]}  B=#{ib} DECODE  P=#{ip} EXTEND rows={P['key'][1]}")
print(f"比较位置 N={N}（A 的末行 vs B 的首行）\n")
# 对齐验证：A 前 N 行 应与 P 的全部行相等
print("对齐验证（A 的前 N 行 vs P 的全部行）:")
for layer in sorted(A["layers"])[:3]:
    ra, rp = A["layers"][layer][:N], P["layers"].get(layer, [])
    if rp:
        d = max(abs(x - y) for x, y in zip(ra, rp))
        print(f"  layer={layer}: 最大差={d:.3e} {'一致' if d < 1e-3 else '不一致!!'}")
print("\n位置 N 的逐层对比:")
for layer in sorted(A["layers"]):
    va = A["layers"][layer][N]
    vb = B["layers"][layer][0]
    print(f"  layer={layer:2d} prefill={va:.4e} decode={vb:.4e} 比值={vb/va if va else float('nan'):.3f}")
