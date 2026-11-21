"""按名字映射对比：我方 _qfnmx_orig_* vs 参考树原名。"""
import ast
import difflib
import os
import sys

R = "/home/mccuseradmin/s5000/ref/sglang-c7a77694439c12af7e83b1df2f900eb8d90ecf1b/python/sglang"
O = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang"


def fns(path):
    src = open(path).read()
    lines = src.splitlines()
    return {n.name: lines[n.lineno - 1:n.end_lineno]
            for n in ast.walk(ast.parse(src))
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}


rel, ours, ref = sys.argv[1], sys.argv[2], sys.argv[3]
a = fns(os.path.join(O, rel)).get(ours, [])
b = fns(os.path.join(R, rel)).get(ref, [])
print(f"我方 {ours}: {len(a)} 行   参考 {ref}: {len(b)} 行\n")
for line in difflib.unified_diff(b, a, fromfile="REF:" + ref, tofile="OURS:" + ours, lineterm="", n=1):
    if "QFNMX" in line and not line.startswith(("---", "+++")):
        continue
    print(line[:132])
