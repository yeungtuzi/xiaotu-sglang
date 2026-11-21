"""比较 PLE 输出：同一前缀在 rows=55 与 rows=56 两次 prefill 下是否相同。"""
import json

P = "/home/mccuseradmin/s5000/probe/ple_dump.jsonl"
rows = [json.loads(L) for L in open(P)]
print("记录数", len(rows), [(r["rows"], r["mode"].split(".")[-1]) for r in rows])
big = [r for r in rows if r["rows"] > 1]
if len(big) < 2:
    print("不足两条 prefill 记录"); raise SystemExit
a, b = big[0], big[1]
n = min(len(a["rowsum"]), len(b["rowsum"]), 55)
d = max(abs(a["rowsum"][i] - b["rowsum"][i]) for i in range(n))
print(f"rows {a['rows']} vs {b['rows']}: 前 {n} 行 rowsum 最大差 = {d:.3e}")
print("前 6 行对比:")
for i in range(min(6, n)):
    print(f"  row{i}: {a['rowsum'][i]:.5f}  vs  {b['rowsum'][i]:.5f}")
if len(big) >= 3:
    c = big[2]
    n2 = min(len(a["rowsum"]), len(c["rowsum"]), 55)
    d2 = max(abs(a["rowsum"][i] - c["rowsum"][i]) for i in range(n2))
    print(f"rows {a['rows']} vs {c['rows']}: 前 {n2} 行最大差 = {d2:.3e}")
