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



_STDLIB = {
    "NamedTuple": "from typing import NamedTuple",
    "Optional": "from typing import Optional",
    "List": "from typing import List",
    "Dict": "from typing import Dict",
    "Tuple": "from typing import Tuple",
    "Set": "from typing import Set",
    "Any": "from typing import Any",
    "Callable": "from typing import Callable",
    "Union": "from typing import Union",
    "Sequence": "from typing import Sequence",
    "Literal": "from typing import Literal",
    "TYPE_CHECKING": "from typing import TYPE_CHECKING",
    "dataclass": "from dataclasses import dataclass",
    "field": "from dataclasses import field",
    "partial": "from functools import partial",
    "lru_cache": "from functools import lru_cache",
    "Enum": "from enum import Enum",
    "defaultdict": "from collections import defaultdict",
    "OrderedDict": "from collections import OrderedDict",
    "deque": "from collections import deque",
    "importlib": "import importlib",
    "os": "import os",
    "sys": "import sys",
    "math": "import math",
    "json": "import json",
    "re": "import re",
    "warnings": "import warnings",
    "logging": "import logging",
    "copy": "import copy",
    "functools": "import functools",
    "itertools": "import itertools",
    "contextlib": "import contextlib",
    "threading": "import threading",
    "time": "import time",
    "random": "import random",
    "hashlib": "import hashlib",
    "pickle": "import pickle",
    "struct": "import struct",
    "np": "import numpy as np",
    "msgspec": "import msgspec",
    "pydantic": "import pydantic",
    "dataclasses_json": "import dataclasses_json",
}


def add_stdlib_import(tgt_file, name):
    line = _STDLIB.get(name)
    if not line:
        return False
    s = open(tgt_file, encoding="utf-8").read()
    if re.search(rf"^from \w+ import .*\b{name}\b", s, re.M) or line + "\n" in s:
        return False
    lines = s.split("\n")
    last = 0
    for i, l in enumerate(lines[:400]):
        if l.startswith("import ") or l.startswith("from "):
            last = i
    lines.insert(last + 1, line)
    open(tgt_file, "w", encoding="utf-8").write("\n".join(lines))
    print(f"    + stdlib import {name}")
    return True


for i in range(60):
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
        if fm and fm.group(1).startswith(TGT) and (add_stdlib_import(fm.group(1), name) or add_import(fm.group(1), name)):
            continue
        print("  ! import fix failed", name)
        break

    m = re.search(r"ModuleNotFoundError: No module named '([\w.]+)'", last)
    if m:
        mod = m.group(1)
        rel = mod.replace(".", "/")
        src_py = os.path.join(FORK, rel + ".py")
        src_dir = os.path.join(FORK, rel)
        dst_py = os.path.join(TGT, rel + ".py")
        dst_dir = os.path.join(TGT, rel)
        if os.path.exists(src_py) and not os.path.exists(dst_py):
            import shutil as _sh
            os.makedirs(os.path.dirname(dst_py), exist_ok=True)
            _sh.copy(src_py, dst_py)
            print("    + copied module", rel)
            continue
        if os.path.isdir(src_dir) and not os.path.isdir(dst_dir):
            import shutil as _sh
            _sh.copytree(src_dir, dst_dir, ignore=_sh.ignore_patterns("__pycache__"))
            print("    + copied package", rel)
            continue
        print("  ! cannot copy", rel)
        break

    print("UNHANDLED:")
    print("\n".join(tail[-8:]))
    break
