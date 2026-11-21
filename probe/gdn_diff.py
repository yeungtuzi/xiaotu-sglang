"""GDN 相关文件逐函数对拍。"""
import ast
import os

R = "/home/mccuseradmin/s5000/ref/sglang-c7a77694439c12af7e83b1df2f900eb8d90ecf1b/python/sglang"
M = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang"
FILES = [
    "srt/layers/attention/linear/gdn_backend.py",
    "srt/layers/attention/linear/kernels/gdn_triton.py",
    "srt/layers/attention/linear/gdn_prefill_graph.py",
]
SKIP = ("QFNMX", "qfnmx", "_qfnmx", "print(", "musa", "MUSA")


def norm(lines):
    out = []
    for ln in lines:
        s = ln.strip()
        if not s or s.startswith("#") or any(k in s for k in SKIP):
            continue
        out.append(s)
    return out


def collect(path):
    try:
        src = open(path, encoding="utf-8").read()
        tree = ast.parse(src)
    except Exception as e:
        return None
    lines = src.splitlines()
    res = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            res.setdefault(node.name, []).append(norm(lines[node.lineno - 1: node.end_lineno]))
    return res


for rel in FILES:
    pa, pb = f"{R}/{rel}", f"{M}/{rel}"
    ok = (os.path.exists(pa), os.path.exists(pb))
    if not all(ok):
        print(f"{rel:48s} 缺失 ref={ok[0]} our={ok[1]}")
        continue
    a, b = collect(pa), collect(pb)
    if a is None or b is None:
        print(f"{rel:48s} 解析失败")
        continue
    bad = []
    for name, bodies in a.items():
        for i, ba in enumerate(bodies):
            bb = b.get(name, [])
            bb = bb[i] if i < len(bb) else None
            if bb is None or ba != bb:
                bad.append(name)
    print(f"{rel:48s} 差异={len(bad):3d}/{len(a):3d}  {bad[:8]}")
