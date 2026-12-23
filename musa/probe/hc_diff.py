"""hyperconnection.py 逐函数 diff。"""
import ast
import difflib

A = "/home/mccuseradmin/s5000/ref/sglang-c7a77694439c12af7e83b1df2f900eb8d90ecf1b/python/sglang/srt/layers/hyperconnection.py"
B = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/hyperconnection.py"


def collect(path):
    src = open(path).read()
    lines = src.splitlines()
    tree = ast.parse(src)
    res = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            res.setdefault(node.name, []).append(lines[node.lineno - 1: node.end_lineno])
    return res


a = collect(A)
b = collect(B)
for name in ("mix", "combine", "_mix_compute", "_combine_compute"):
    for i in range(min(len(a.get(name, [])), len(b.get(name, [])))):
        d = list(difflib.unified_diff(a[name][i], b[name][i], fromfile=f"REF:{name}",
                                     tofile=f"OUR:{name}", lineterm="", n=1))
        body = [x for x in d if x.startswith(("+", "-")) and not x.startswith(("+++", "---"))]
        if body:
            print(f"\n===== {name} ({len(body)} 行差异) =====")
            print("\n".join(d[:60]))
