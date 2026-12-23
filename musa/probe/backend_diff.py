"""逐函数对比 qwen_sparse_attn_backend.py（我方 vs 参考树），忽略 QFNMX 探针行。"""
import ast
import difflib
import os

R = "/home/mccuseradmin/s5000/ref/sglang-c7a77694439c12af7e83b1df2f900eb8d90ecf1b/python/sglang"
O = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang"
REL = "srt/layers/attention/qwen_sparse_attn_backend.py"


def fns(path):
    src = open(path).read()
    lines = src.splitlines()
    out = {}
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out[node.name] = lines[node.lineno - 1:node.end_lineno]
    return out


def norm(ls):
    r = []
    for ln in ls:
        s = ln.strip()
        if not s or s.startswith("#") or "QFNMX" in s:
            continue
        r.append(s)
    return r


a = fns(os.path.join(O, REL))
b = fns(os.path.join(R, REL))
print(f"我方函数 {len(a)} 个，参考树 {len(b)} 个")
print(f"我方独有: {sorted(set(a) - set(b))[:8]}")
print(f"参考独有: {sorted(set(b) - set(a))[:8]}\n")
diff = []
for name in a:
    if name not in b:
        continue
    la, lb = norm(a[name]), norm(b[name])
    if la != lb:
        d = list(difflib.unified_diff(lb, la, lineterm="", n=0))
        adds = [x for x in d if x.startswith("+") and not x.startswith("+++")]
        dels = [x for x in d if x.startswith("-") and not x.startswith("---")]
        diff.append((len(adds) + len(dels), name, adds, dels, len(la), len(lb)))
diff.sort(reverse=True)
print(f"有差异的函数 {len(diff)} 个（按差异行数排序）")
for n, name, adds, dels, la, lb in diff:
    print(f"\n[{name}] 差异 {n} 行 (我方 {la} / 参考 {lb})")
    for x in (dels + adds)[:8]:
        print("   ", x[:125])
