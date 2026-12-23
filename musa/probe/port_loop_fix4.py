"""移植导入修复循环 v4：cannot import / NameError（自动补 import）/ 缺 Env。"""
import ast
import os
import re
import subprocess

PY = "/root/.virtualenvs/sglang-default/bin/python"
FORK = "/home/mccuseradmin/s5000/sglang-qsa/python"
TGT = "/home/mccuseradmin/s5000/sgl-0521"
ENV = dict(os.environ)
ENV["PYTHONPATH"] = f"/home/mccuseradmin/s5000/pylibs:{TGT}"
ENV["MUSA_VISIBLE_DEVICES"] = "0"
ENV["TMPDIR"] = "/home/mccuseradmin/s5000/tmp"
MERGE = "/home/mccuseradmin/s5000/probe/merge_missing_symbols.py"

_index = None


def build_index():
    """fork 树中每个顶层符号 -> 模块路径（优先 srt/layers, srt, kernels）。"""
    global _index
    if _index is not None:
        return _index
    idx = {}
    roots = ["sglang/srt/layers", "sglang/srt", "sglang/kernels"]
    for root in roots:
        base = os.path.join(FORK, root)
        for dirpath, dirnames, files in os.walk(base):
            dirnames[:] = [d for d in dirnames if d != "__pycache__"]
            for f in files:
                if not f.endswith(".py"):
                    continue
                p = os.path.join(dirpath, f)
                try:
                    tree = ast.parse(open(p, encoding="utf-8").read())
                except Exception:
                    continue
                mod = os.path.relpath(p, FORK)[:-3].replace("/", ".")
                for node in tree.body:
                    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                        idx.setdefault(node.name, mod)
                    elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                        idx.setdefault(node.targets[0].id, mod)
                    elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                        idx.setdefault(node.target.id, mod)
    _index = idx
    return idx


def add_import(tgt_file, name):
    mod = build_index().get(name)
    if not mod:
        return False
    mod = mod.replace("sglang.srt.layers.layer_boundary", "sglang.srt.layers.layer_boundary_qsa")
    line = f"from {mod} import {name}\n"
    s = open(tgt_file, encoding="utf-8").read()
    if line in s:
        return False
    # 插到最后一个 import 之后
    lines = s.split("\n")
    last = 0
    for i, l in enumerate(lines[:400]):
        if l.startswith("import ") or l.startswith("from "):
            last = i
    lines.insert(last + 1, line.rstrip())
    open(tgt_file, "w", encoding="utf-8").write("\n".join(lines))
    print(f"    + import {name} from {mod}")
    return True


for i in range(40):
    r = subprocess.run([PY, "-c", "import sglang.srt.models.qwen4_exp"],
                       capture_output=True, text=True, env=ENV, cwd="/home/mccuseradmin/s5000")
    if r.returncode == 0:
        print(f"[{i}] IMPORT_OK")
        break
    tail = [l for l in r.stderr.strip().splitlines() if l.strip()]
    last = tail[-1] if tail else "?"
    print(f"[{i}] {last[:120]}")

    m = re.search(r"cannot import name '(\w+)' from '([\w.]+)'", last)
    if m:
        name, mod = m.groups()
        rel = mod.replace(".", "/")
        src, dst = os.path.join(FORK, rel + ".py"), os.path.join(TGT, rel + ".py")
        if os.path.exists(src) and os.path.exists(dst):
            subprocess.run([PY, MERGE, src, dst], capture_output=True, text=True)
            continue
        print("  ! merge failed", rel)
        break

    m = re.search(r"NameError: name '(\w+)' is not defined", last)
    if m:
        name = m.group(1)
        frames = [l for l in tail if l.strip().startswith('File "')]
        fm = re.search(r'File "([^"]+)"', frames[-1]) if frames else None
        if fm and fm.group(1).startswith(TGT) and add_import(fm.group(1), name):
            continue
        print("  ! import fix failed", name)
        break

    print("UNHANDLED:")
    print("\n".join(tail[-8:]))
    break
