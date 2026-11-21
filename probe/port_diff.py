"""只对比移植涉及的自包含文件。"""
import ast
import os

A_ROOT = "/home/mccuseradmin/s5000/ref/sglang-c7a77694439c12af7e83b1df2f900eb8d90ecf1b/python/sglang"
B_ROOT = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang"
FILES = [
    "srt/layers/hyperconnection.py",
    "srt/layers/n_gram_embedding.py",
    "srt/layers/attention/qsa/sparse_attn.py",
    "srt/layers/attention/qsa/qsa_indexer.py",
    "srt/layers/attention/qsa/mqa.py",
    "srt/layers/attention/qsa/fused_kv.py",
    "srt/layers/attention/qsa/kernel.py",
    "srt/layers/attention/qsa/metadata.py",
]
SKIP = ("_qfnmx", "QFNMX", "qfnmx", "print(", "import os as", "globals()")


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
        return None, str(e)
    lines = src.splitlines()
    res = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            res.setdefault(node.name, []).append(norm(lines[node.lineno - 1: node.end_lineno]))
    return res, None


for rel in FILES:
    pa, pb = os.path.join(A_ROOT, rel), os.path.join(B_ROOT, rel)
    if not (os.path.exists(pa) and os.path.exists(pb)):
        print(f"{rel:52s} 缺失 (ref={os.path.exists(pa)} our={os.path.exists(pb)})")
        continue
    a, ea = collect(pa)
    b, eb = collect(pb)
    if a is None or b is None:
        print(f"{rel:52s} 解析失败 {ea or eb}")
        continue
    names = []
    for name, bodies in a.items():
        for i, ba in enumerate(bodies):
            bb = b.get(name, [])
            bb = bb[i] if i < len(bb) else None
            if bb is None or ba != bb:
                names.append(name)
    print(f"{rel:52s} 差异函数={len(names):3d}/{len(a):3d}  {names[:6]}")
