"""kernel.py / metadata.py 差异函数 diff。"""
import ast
import difflib

R = "/home/mccuseradmin/s5000/ref/sglang-c7a77694439c12af7e83b1df2f900eb8d90ecf1b/python/sglang/srt/layers/attention/qsa"
M = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/qsa"


def collect(path):
    src = open(path).read()
    lines = src.splitlines()
    tree = ast.parse(src)
    res = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            res.setdefault(node.name, []).append(lines[node.lineno - 1: node.end_lineno])
    return res


for rel, fns in (("kernel.py", ["qsa_fast_topk", "expand_qsa_block_indices"]),
                 ("metadata.py", ["get_prefill_mqa_inputs"]),
                 ("mqa.py", ["qsa_mqa_prefill", "qsa_mqa_decode", "_prefill_num_stages"])):
    a = collect(f"{R}/{rel}")
    b = collect(f"{M}/{rel}")
    for fn in fns:
        for i in range(min(len(a.get(fn, [])), len(b.get(fn, [])))):
            d = list(difflib.unified_diff(a[fn][i], b[fn][i], fromfile=f"REF:{fn}",
                                         tofile=f"OUR:{fn}", lineterm="", n=1))
            keep = [x for x in d if x.startswith(("+", "-")) and not x.startswith(("+++", "---"))
                    and "QFNMX" not in x and "print(" not in x and "__import__" not in x
                    and "globals()" not in x]
            if keep:
                print(f"\n===== {rel}:{fn} ({len(keep)} 行实质差异) =====")
                print("\n".join([x for x in d if "QFNMX" not in x and "__import__" not in x][:45]))
