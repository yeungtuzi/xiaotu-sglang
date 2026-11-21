"""整树逐函数对比：参考实现 vs 我们的树（过滤 QFNMX 探针行）。"""
import ast
import os
import re

A_ROOT = "/home/mccuseradmin/s5000/ref/sglang-c7a77694439c12af7e83b1df2f900eb8d90ecf1b/python/sglang"
B_ROOT = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang"
SKIP = ("_qfnmx", "QFNMX", "qfnmx", "print(", "import os as", "globals()")


def norm(lines):
    out = []
    for ln in lines:
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        if any(k in s for k in SKIP):
            continue
        out.append(s)
    return out


def collect(path):
    try:
        src = open(path, encoding="utf-8").read()
        tree = ast.parse(src)
    except Exception:
        return None
    lines = src.splitlines()
    res = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            res.setdefault(node.name, []).append(norm(lines[node.lineno - 1: node.end_lineno]))
    return res


rows = []
for dirpath, _dirs, files in os.walk(A_ROOT):
    for f in files:
        if not f.endswith(".py"):
            continue
        pa = os.path.join(dirpath, f)
        rel = os.path.relpath(pa, A_ROOT)
        pb = os.path.join(B_ROOT, rel)
        if not os.path.exists(pb):
            continue
        a = collect(pa)
        b = collect(pb)
        if a is None or b is None:
            continue
        ndiff = 0
        names = []
        for name, bodies in a.items():
            for i, ba in enumerate(bodies):
                bb = b.get(name, [])
                bb = bb[i] if i < len(bb) else None
                if bb is None or ba != bb:
                    ndiff += 1
                    names.append(name)
        if ndiff:
            rows.append((ndiff, rel, names[:4]))
rows.sort(key=lambda r: -r[0])
print(f"有语义差异的文件数={len(rows)}")
for nd, rel, names in rows[:22]:
    print(f"  {nd:3d} 个函数  {rel:58s} {names}")
