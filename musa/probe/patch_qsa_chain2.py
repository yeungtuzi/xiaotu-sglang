"""在函数体第一行插入入口打印（正确处理多行签名）。"""
import ast
import re

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/qsa/sparse_attn.py"
s = open(p).read()
if "QSA_CHAIN" in s:
    print("already"); raise SystemExit(0)
TPL = (
    "    try:  # QSA_CHAIN\n"
    "        import os as _oc\n"
    "\n"
    "        if _oc.environ.get(\"QFNMX_QSA_CHAIN\", \"0\") == \"1\":\n"
    "            print(f\"[QSA_CHAIN] __NAME__ rows={q.shape[0]}\", flush=True)\n"
    "    except Exception:\n"
    "        pass\n"
)
lines = s.splitlines(True)
out = []
pending = None
for L in lines:
    out.append(L)
    if pending is None:
        m = re.match(r"def (\w+)\(", L)
        if m:
            if L.rstrip().endswith(":"):
                out.append(TPL.replace("__NAME__", m.group(1)))
            else:
                pending = m.group(1)
    elif L.rstrip().endswith(":"):
        out.append(TPL.replace("__NAME__", pending))
        pending = None
s2 = "".join(out)
ast.parse(s2)
open(p, "w").write(s2)
print("chain probes installed (signature-aware)")
