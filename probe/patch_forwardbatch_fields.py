"""ForwardBatch 字段名差异（不依赖缩进的全局替换）。"""
p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(p).read()
if "QFNMX fb compat" in s:
    print("already")
    raise SystemExit(0)
attr = "forward_batch.global_num_token_non_padded_cpu"
repl = (
    "getattr(\n"
    "            forward_batch,\n"
    '            "global_num_token_non_padded_cpu",\n'
    '            getattr(forward_batch, "num_token_non_padded_cpu", None),  # QFNMX fb compat\n'
    "        )"
)
n = s.count(attr)
s = s.replace(attr, repl)
open(p, "w").write(s)
import ast
ast.parse(s)
print("replaced", n)
