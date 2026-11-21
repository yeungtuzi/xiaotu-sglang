"""打印指定函数在参考与本地之间的 unified diff。"""
import ast
import difflib
import sys

A = "/home/mccuseradmin/s5000/ref/sglang-c7a77694439c12af7e83b1df2f900eb8d90ecf1b/python/sglang/srt/models/qwen4_exp.py"
B = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"


def get(path, name):
    src = open(path).read()
    lines = src.splitlines()
    tree = ast.parse(src)
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            out.append(lines[node.lineno - 1: node.end_lineno])
    return out


for fn in sys.argv[1:]:
    a = get(A, fn)
    b = get(B, fn)
    for i in range(min(len(a), len(b))):
        d = list(difflib.unified_diff(a[i], b[i], fromfile=f"REF:{fn}", tofile=f"OUR:{fn}", lineterm="", n=2))
        if d:
            print(f"\n===== {fn}[{i}] =====")
            print("\n".join(d[:70]))
