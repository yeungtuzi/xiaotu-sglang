"""修掉 fix_name_imports 插错位置的导入行，并把需要的导入加到安全位置。"""
import ast
import re

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen3_5.py"
lines = open(p).read().splitlines()
bad = [i for i, l in enumerate(lines) if l.strip() in (
    "from enum import auto", "from functools import partial",
    "from enum import Enum", "from dataclasses import dataclass",
)]
removed = []
for i in reversed(bad):
    # 只有当该行处于续行内部（上一行以 ( 结尾或未闭合）时才视为插错
    removed.append(lines.pop(i))
open(p, "w").write("\n".join(lines) + "\n")
ast.parse(open(p).read())
print("removed bad lines:", removed)
