"""逐函数体对比：参考实现 vs 我们的树。"""
import ast
import difflib
import re

A = "/home/mccuseradmin/s5000/ref/sglang-c7a77694439c12af7e83b1df2f900eb8d90ecf1b/python/sglang/srt/models/qwen4_exp.py"
B = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"


def norm(lines):
    out = []
    for ln in lines:
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        s = re.sub(r"\s+#\s.*$", "", s)
        out.append(s)
    return out


def collect(path):
    src = open(path).read()
    lines = src.splitlines()
    tree = ast.parse(src)
    res = {}
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        seg = lines[node.lineno - 1: node.end_lineno]
        res.setdefault(node.name, []).append(norm(seg))
    return res


a = collect(A)
b = collect(B)
diffs = []
for name, bodies in a.items():
    if name not in b:
        diffs.append((name, -1, "MISSING"))
        continue
    # 同名函数可能多份（不同类），逐一对齐
    for i, ba in enumerate(bodies):
        bb = b[name][i] if i < len(b[name]) else None
        if bb is None:
            diffs.append((name, -1, "MISSING_OVERLOAD"))
            continue
        if ba != bb:
            sm = difflib.SequenceMatcher(None, ba, bb)
            nd = sum(1 for op in sm.get_opcodes() if op[0] != "equal")
            diffs.append((name, nd, f"DIFF {len(ba)}→{len(bb)}"))
print(f"参考函数数={sum(len(v) for v in a.values())}  有差异={len(diffs)}")
for name, nd, tag in sorted(diffs, key=lambda x: -x[1])[:25]:
    print(f"  {nd:4d} 处差异  {name:45s} {tag}")
