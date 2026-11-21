"""对比 MUSA 版 FLA 与 XPU 参考版 FLA 的 kernel 体。"""
import ast
import difflib
import os

BASE = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang"
A = os.path.join(BASE, "kernels/ops/attention/fla")
B = os.path.join(BASE, "srt/hardware_backend/xpu/kernels/fla")


def fns(path):
    out = {}
    try:
        src = open(path).read()
        tree = ast.parse(src)
    except Exception:
        return out
    lines = src.splitlines()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            body = lines[node.lineno - 1:node.end_lineno]
            out[node.name] = body
    return out


files = sorted(f for f in os.listdir(A) if f.endswith(".py"))
print(f"MUSA fla 文件 {len(files)} 个\n")
for f in files:
    fa = fns(os.path.join(A, f))
    fb = fns(os.path.join(B, f))
    if not fb:
        print(f"[{f}] XPU 无对应文件")
        continue
    for name in fa:
        if name not in fb:
            continue
        la = [ln.strip() for ln in fa[name] if ln.strip() and not ln.strip().startswith("#")]
        lb = [ln.strip() for ln in fb[name] if ln.strip() and not ln.strip().startswith("#")]
        if la == lb:
            continue
        d = list(difflib.unified_diff(lb, la, lineterm="", n=0))
        adds = [x for x in d if x.startswith("+") and not x.startswith("+++")]
        dels = [x for x in d if x.startswith("-") and not x.startswith("---")]
        print(f"[{f}] {name}: MUSA {len(la)} 行 vs XPU {len(lb)} 行, +{len(adds)}/-{len(dels)}")
        for x in (adds + dels)[:6]:
            print("   ", x[:120])
