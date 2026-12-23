"""给所有 attention 入口的 return out 前插入 dump，标签=函数名。"""
import ast
import re

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/qsa/sparse_attn.py"
s = open(p).read()
if "KV_CONSIST_ALL" in s:
    print("already"); raise SystemExit(0)
lines = s.splitlines(True)
out = []
cur = None
inserted = []
for i, L in enumerate(lines):
    m = re.match(r"def (\w+)\(", L)
    if m:
        cur = m.group(1)
    if L == "    return out\n" and cur:
        out.append(f'''    try:  # KV_CONSIST_ALL
        import json as _jk2
        import os as _ok2

        if _ok2.environ.get("QFNMX_KV_CONSIST", "0") == "1":
            with open("/home/mccuseradmin/s5000/probe/kv_consist.jsonl", "a") as _fk2:
                _fk2.write(_jk2.dumps({{"fn": "{cur}", "rows": int(out.shape[0]),
                                       "last_sum": round(float(out[-1].float().abs().sum()), 4)}}) + "\\n")
    except Exception as _ek2:
        print(f"[KV_CONSIST_ALL] fail {{_ek2}}", flush=True)
''')
        inserted.append(cur)
    out.append(L)
s2 = "".join(out)
ast.parse(s2)
open(p, "w").write(s2)
print("patched functions:", inserted)
