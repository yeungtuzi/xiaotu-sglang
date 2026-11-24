import ast
p = "/h/sglang-qsa/python/sglang/kernels/ops/attention/dsv4/qfnmx_musa_ops.py"
s = open(p).read()
old = """    slots = _slots(indices)"""
new = """    if k_cache.dtype != torch.uint8:
        k_cache = k_cache.view(torch.uint8)
    if extra_k_cache is not None and extra_k_cache.dtype != torch.uint8:
        extra_k_cache = extra_k_cache.view(torch.uint8)

    slots = _slots(indices)"""
assert old in s, "anchor"
s = s.replace(old, new, 1)
ast.parse(s)
open(p, "w").write(s)
print("cache dtype normalized")
