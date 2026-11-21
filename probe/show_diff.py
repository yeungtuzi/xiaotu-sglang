"""展示指定函数的真实 diff。"""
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


rel = sys.argv[1]
name = sys.argv[2]
a = fns(os.path.join(O, rel)).get(name, [])
b = fns(os.path.join(R, rel)).get(name, [])


def norm(ls):
    return [l for l in ls if l.strip() and "QFNMX" not in l]


for line in difflib.unified_diff(norm(b), norm(a), fromfile="REF", tofile="OURS", lineterm="", n=1):
    print(line[:130])
