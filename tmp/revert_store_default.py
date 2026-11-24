import ast
p = "/h/sglang-qsa/python/sglang/kernels/ops/attention/dsv4/qfnmx_musa_ops.py"
s = open(p).read()
s = s.replace('''if __import__("os").environ.get("QFNMX_STORE_UPSTREAM", "1") == "1":''',
              '''if __import__("os").environ.get("QFNMX_STORE_UPSTREAM", "0") == "1":''')
ast.parse(s)
open(p, "w").write(s)
print("upstream store default -> off (known-good path restored)")
