"""dump 门槛改成任意 prefill（>=8 行），每次覆盖写。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/qsa/sparse_attn.py"
lines = open(p).read().splitlines(True)
i = next(k for k, L in enumerate(lines) if 'QFNMX_QSA_DUMP") == "1"' in L)
# 替换两行条件为单行
lines[i] = '    if _os_d.environ.get("QFNMX_QSA_DUMP") == "1" and indices.shape[0] >= 8:\n'
assert lines[i + 1].strip().startswith("and not globals()"), lines[i + 1]
lines[i + 1] = ""
# 删掉 _qsa_dump_done 赋值行
j = next(k for k in range(i, i + 6) if "_qsa_dump_done\"] = True" in lines[k])
lines[j] = ""
s2 = "".join(lines)
ast.parse(s2)
open(p, "w").write(s2)
print("dump -> >=8 rows, always overwrite")
