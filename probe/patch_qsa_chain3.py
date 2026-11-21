"""入口打印（跳过 @triton.jit 等 kernel）。"""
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
skip = False
decos = []
for L in lines:
    st = L.strip()
    if st.startswith("@"):
        decos.append(st)
        out.append(L)
        continue
    m = re.match(r"def (\w+)\(", L)
    if m:
        skip = any(("jit" in d) or ("autotune" in d) for d in decos)
        decos = []
        out.append(L)
        if skip:
            pending = None
            continue
        if L.rstrip().endswith(":"):
            out.append(TPL.replace("__NAME__", m.group(1)))
        else:
            pending = m.group(1)
        continue
    if st:
        decos = []
    out.append(L)
    if pending is not None and L.rstrip().endswith(":"):
        out.append(TPL.replace("__NAME__", pending))
        pending = None
s2 = "".join(out)
ast.parse(s2)
open(p, "w").write(s2)
print("chain probes installed (jit-skipping)")
