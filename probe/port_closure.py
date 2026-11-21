"""传递闭包补齐：从移植入口文件出发，把 fork 中缺失的 sglang.* 模块整体复制过来。"""
import ast
import os
import re
import shutil

FORK = "/home/mccuseradmin/s5000/sglang-qsa/python"
TGT = "/home/mccuseradmin/s5000/sgl-0521"
ENTRY = [
    "sglang/srt/models/qwen4_exp.py",
    "sglang/srt/models/qwen3_5.py",
    "sglang/srt/layers/hyperconnection.py",
    "sglang/srt/layers/utils/layer_list.py",
    "sglang/srt/layers/offloader.py",
    "sglang/srt/layers/fp8_hc_mix.py",
    "sglang/srt/layers/fp8_shared_expert.py",
    "sglang/srt/layers/lm_head_quant.py",
    "sglang/srt/layers/hc_mix_flydsl.py",
    "sglang/srt/layers/moe/qwen4_decode.py",
]

WS = 40  # 每轮最多复制数

def exists_in(mod):
    rel = mod.replace(".", "/")
    return (
        os.path.exists(os.path.join(TGT, rel + ".py"))
        or os.path.isdir(os.path.join(TGT, rel))
    )

def fork_path(mod):
    rel = mod.replace(".", "/")
    p_py = os.path.join(FORK, rel + ".py")
    p_dir = os.path.join(FORK, rel)
    if os.path.exists(p_py):
        return p_py, p_py
    if os.path.isdir(p_dir):
        return p_dir, p_dir
    return None, None

def imports_of(path):
    try:
        src = open(path, encoding="utf-8", errors="ignore").read()
    except Exception:
        return set()
    mods = set(re.findall(r"^\s*(?:from|import)\s+(sglang[\w.]*)", src, re.M))
    return mods

queue = [os.path.join(TGT, e) for e in ENTRY]
seen = set()
copied = []

while queue and len(copied) < WS:
    cur = queue.pop(0)
    if cur in seen or not os.path.exists(cur):
        continue
    seen.add(cur)
    if os.path.isdir(cur):
        files = [os.path.join(cur, f) for f in os.listdir(cur) if f.endswith(".py")]
    else:
        files = [cur]
    for f in files:
        for mod in imports_of(f):
            if mod.startswith("sglang.srt.layers.layer_boundary"):
                continue
            if exists_in(mod):
                continue
            src, dst = fork_path(mod)
            if not src:
                continue
            link_dir = os.path.dirname(dst)
            os.makedirs(link_dir, exist_ok=True)
            try:
                if os.path.isdir(src):
                    shutil.copytree(src, dst, dirs_exist_ok=True,
                                    ignore=shutil.ignore_patterns("__pycache__"))
                else:
                    shutil.copy(src, dst)
            except Exception as e:
                print("  ! copy failed", mod, str(e)[:60])
                continue
            copied.append(mod)
            queue.append(dst)
            if len(copied) >= WS:
                break

print(f"copied {len(copied)} missing modules")
for m in copied[:20]:
    print("  +", m)
