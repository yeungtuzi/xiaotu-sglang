"""全量审计：我方 vs 参考树，按文件汇总函数级差异（剔除 QFNMX 探针行与探针包装）。"""
import ast
import os

R = "/home/mccuseradmin/s5000/ref/sglang-c7a77694439c12af7e83b1df2f900eb8d90ecf1b/python/sglang"
O = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang"

TARGETS = [
    "srt/layers/attention/qsa/sparse_attn.py",
    "srt/layers/attention/qsa/qsa_indexer.py",
    "srt/layers/attention/qsa/metadata.py",
    "srt/layers/attention/qsa/glue.py",
    "srt/layers/attention/qsa/mqa.py",
    "srt/layers/attention/qsa/fused_kv.py",
    "srt/layers/attention/qsa/kernel.py",
    "srt/layers/attention/qwen_sparse_attn_backend.py",
    "srt/layers/hyperconnection.py",
    "srt/models/qwen4_exp.py",
]


def fns(path):
    try:
        src = open(path).read()
    except FileNotFoundError:
        return None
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


print(f"{'文件':52s} {'函数':>5s} {'有差异':>6s}  说明")
print("-" * 100)
total_diff = 0
for rel in TARGETS:
    a = fns(os.path.join(O, rel))
    b = fns(os.path.join(R, rel))
    if a is None:
        print(f"{rel:52s} 我方缺失")
        continue
    if b is None:
        print(f"{rel:52s} 参考树无此文件（我方新增）")
        continue
    common = [n for n in a if n in b]
    diffs = []
    for n in common:
        ra, rb = norm(a[n]), norm(b[n])
        if ra != rb:
            d = sum(1 for i in range(max(len(ra), len(rb)))
                    if i >= len(ra) or i >= len(rb) or ra[i] != rb[i])
            diffs.append((d, n))
    diffs.sort(reverse=True)
    total_diff += len(diffs)
    only_a = sorted(set(a) - set(b))
    only_b = sorted(set(b) - set(a))
    print(f"{rel:52s} {len(a):5d} {len(diffs):6d}  我方独有{len(only_a)} 参考独有{len(only_b)}")
    for d, n in diffs[:6]:
        print(f"      └─ {n:44s} 差异 {d:3d} 行")
    if only_a:
        print(f"      └─ 我方独有: {', '.join(only_a[:5])}")
    if only_b:
        print(f"      └─ 参考独有: {', '.join(only_b[:5])}")
print("-" * 100)
print(f"合计有差异函数: {total_diff}")
