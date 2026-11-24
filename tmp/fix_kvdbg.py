import ast
p = "/h/sglang-qsa/python/sglang/kernels/ops/attention/dsv4/qfnmx_musa_ops.py"
s = open(p).read()
old = '''            f"dt={k_cache.dtype} page={_PAGE_SIZE} slots={slots[:6].tolist()} "'''
new = '''            f"dt={k_cache.dtype} page={_PAGE_SIZE} idx={indices[:6].tolist() if indices is not None else None} "'''
assert old in s, "anchor"
s = s.replace(old, new, 1)
ast.parse(s)
open(p, "w").write(s)
print("kvdbg fixed")
