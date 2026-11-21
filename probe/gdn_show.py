"""gdn_triton.py 的 extend/packed_decode 详细 diff。"""
import ast
import difflib

R = "/home/mccuseradmin/s5000/ref/sglang-c7a77694439c12af7e83b1df2f900eb8d90ecf1b/python/sglang/srt/layers/attention/linear/kernels/gdn_triton.py"
M = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/linear/kernels/gdn_triton.py"


def collect(path):
    src = open(path).read()
    lines = src.splitlines()
    tree = ast.parse(src)
    res = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            res.setdefault(node.name, []).append(lines[node.lineno - 1: node.end_lineno])
    return res


a, b = collect(R), collect(M)
for fn in ("extend", "packed_decode"):
    for i in range(min(len(a.get(fn, [])), len(b.get(fn, [])))):
        d = list(difflib.unified_diff(a[fn][i], b[fn][i], fromfile=f"REF:{fn}",
                                     tofile=f"OUR:{fn}", lineterm="", n=2))
        print(f"\n===== {fn} =====")
        print("\n".join(d[:60]))
