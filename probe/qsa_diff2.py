"""fused_kv.py 全量 + qsa_indexer 关键函数 diff。"""
import ast
import difflib
import sys

R = "/home/mccuseradmin/s5000/ref/sglang-c7a77694439c12af7e83b1df2f900eb8d90ecf1b/python/sglang"
M = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang"


def collect(path):
    src = open(path).read()
    lines = src.splitlines()
    tree = ast.parse(src)
    res = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            res.setdefault(node.name, []).append(lines[node.lineno - 1: node.end_lineno])
    return res


CASES = [
    ("srt/layers/attention/qsa/fused_kv.py", ["_qsa_fused_kv_prepare", "fused_kv_prepare"]),
    ("srt/layers/attention/qsa/qsa_indexer.py", ["select_prefill_tokens", "_use_fused_prep"]),
]
maxn = int(sys.argv[1]) if len(sys.argv) > 1 else 60
for rel, fns in CASES:
    a = collect(f"{R}/{rel}")
    b = collect(f"{M}/{rel}")
    for fn in fns:
        for i in range(min(len(a.get(fn, [])), len(b.get(fn, [])))):
            d = list(difflib.unified_diff(a[fn][i], b[fn][i], fromfile=f"REF:{fn}",
                                         tofile=f"OUR:{fn}", lineterm="", n=1))
            keep = [x for x in d if x.startswith(("+", "-", "@")) and not x.startswith(("+++", "---"))]
            if keep:
                print(f"\n===== {rel.split('/')[-1]}:{fn} ({len(keep)} 行差) =====")
                print("\n".join(d[:maxn]))
