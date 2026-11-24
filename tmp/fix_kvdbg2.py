import ast
p = "/h/sglang-qsa/python/sglang/kernels/ops/attention/dsv4/qfnmx_musa_ops.py"
s = open(p).read()
s = s.replace('''            f"lens={lens[:4].tolist()}",\n''', '')
ast.parse(s)
open(p, "w").write(s)
print("removed lens from kvdbg")
