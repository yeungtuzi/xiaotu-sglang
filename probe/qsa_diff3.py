"""sparse_attn.py 差异函数 diff。"""
import ast
import difflib

R = "/home/mccuseradmin/s5000/ref/sglang-c7a77694439c12af7e83b1df2f900eb8d90ecf1b/python/sglang/srt/layers/attention/qsa/sparse_attn.py"
M = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/qsa/sparse_attn.py"


def collect(path):
    src = open(path).read()
    lines = src.splitlines()
    tree = ast.parse(src)
    res = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            res.setdefault(node.name, []).append(lines[node.lineno - 1: node.end_lineno])
    return res


a = collect(R)
b = collect(M)
for fn in ("_get_best_config", "sparse_gqa_fwd_interface_triton", "sparse_gqa_paged_prefill_triton"):
    for i in range(min(len(a.get(fn, [])), len(b.get(fn, [])))):
        d = list(difflib.unified_diff(a[fn][i], b[fn][i], fromfile=f"REF:{fn}",
                                     tofile=f"OUR:{fn}", lineterm="", n=1))
        keep = [x for x in d if x.startswith(("+", "-")) and not x.startswith(("+++", "---"))
                and "QFNMX" not in x and "print(" not in x]
        if keep:
            print(f"\n===== {fn} ({len(keep)} 行实质差异) =====")
            print("\n".join(d[:50]))
