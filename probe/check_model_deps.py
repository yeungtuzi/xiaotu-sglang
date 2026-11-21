"""检查 fork 模型相关文件的 sglang 依赖在 0.5.21 树中是否齐全。"""
import os
import re

FORK = "/home/mccuseradmin/s5000/sglang-qsa/python"
TGT = "/home/mccuseradmin/s5000/sgl-0521"
FILES = [
    "sglang/srt/models/qwen4_exp.py",
    "sglang/srt/layers/hyperconnection.py",
]

def mod_to_path(mod):
    return mod.replace(".", "/")

missing = {}
for rel in FILES:
    src = os.path.join(FORK, rel)
    txt = open(src, encoding="utf-8", errors="ignore").read()
    mods = set()
    for m in re.finditer(r"^\s*(?:from|import)\s+(sglang[\w.]*)", txt, re.M):
        mods.add(m.group(1))
    for mod in sorted(mods):
        p_pkg = os.path.join(TGT, mod_to_path(mod))
        if os.path.isdir(p_pkg) or os.path.exists(p_pkg + ".py"):
            continue
        missing.setdefault(rel, []).append(mod)

for rel, mods in missing.items():
    print(f"{rel}: {len(mods)} missing")
    for m in mods:
        print("   ", m)
if not missing:
    print("ALL_DEPS_PRESENT")
