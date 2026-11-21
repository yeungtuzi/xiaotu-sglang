"""从 row_probe.jsonl 中配对：EXTEND(N+1) 的最后一行 vs 随后 DECODE 的第一行。"""
import json

rows = [json.loads(L) for L in open("/home/mccuseradmin/s5000/probe/row_probe.jsonl")]
print(f"共 {len(rows)} 条记录")
# 找最后一个 EXTEND 及其后的 DECODE
last_ext = max(i for i, r in enumerate(rows) if r["mode"].endswith("EXTEND"))
ext = [r for r in rows if r["mode"].endswith("EXTEND") and r["rows"] == rows[last_ext]["rows"]][-5:]
dec = [r for r in rows[last_ext:] if r["mode"].endswith("DECODE")][:5]
print(f"EXTEND rows={rows[last_ext]['rows']}, 其后 DECODE 数={len([r for r in rows[last_ext:] if r['mode'].endswith('DECODE')])}")
for a in ext:
    b = next((r for r in dec if r["layer"] == a["layer"]), None)
    if b is None:
        continue
    va = a["rowabs"][-1]
    vb = b["rowabs"][0]
    ratio = vb / va if va else float("nan")
    print(f"layer={a['layer']:2d} prefill_last={va:.4e} decode={vb:.4e} 比值={ratio:.3f}")
