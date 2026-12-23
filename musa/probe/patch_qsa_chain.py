"""在每个 QSA 函数入口打印，看清 prefill/decode 调用链。"""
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
for L in lines:
    out.append(L)
    m = re.match(r"def (\w+)\(", L)
    if m:
        out.append(TPL.replace("__NAME__", m.group(1)))
s2 = "".join(out)
ast.parse(s2)
open(p, "w").write(s2)
print("chain probes installed")
