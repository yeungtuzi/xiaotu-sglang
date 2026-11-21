"""修 _qfnmx_hc_mix_tail：torch 分支是 (m*h).mean(-2)，kernel 里多了 sigmoid。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/hyperconnection.py"
s = open(p).read()
old = "    acc += _tlh_l.sigmoid(m) * h"
new = "    acc += m * h  # QFNMX_HC_FIX: 与 torch 分支 (m*h).mean(-2) 严格一致"
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new, 1)
ast.parse(s)
open(p, "w").write(s)
print("hc kernel sigmoid removed")
