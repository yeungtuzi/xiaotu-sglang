"""限制 PLE dump 只在 EXTEND 模式执行（避免 graph 捕获期同步）。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(p).read()
old = '            if _o.environ.get("QFNMX_PLE_DUMP", "0") == "1":'
new = ('            if (_o.environ.get("QFNMX_PLE_DUMP", "0") == "1"\n'
       '                    and "EXTEND" in str(forward_batch.forward_mode)\n'
       '                    and embeddings.shape[0] > 1):')
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new, 1)
ast.parse(s)
open(p, "w").write(s)
print("ple dump restricted to EXTEND")
