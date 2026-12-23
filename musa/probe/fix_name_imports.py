"""给文件补常见 typing/stdlib 导入（AST 定位插入点，避免插进续行）。"""
import ast
import re
import sys

MAP = {
    "Optional": "from typing import Optional",
    "Any": "from typing import Any",
    "Dict": "from typing import Dict",
    "List": "from typing import List",
    "Tuple": "from typing import Tuple",
    "Union": "from typing import Union",
    "Callable": "from typing import Callable",
    "Sequence": "from typing import Sequence",
    "Iterable": "from typing import Iterable",
    "Enum": "from enum import Enum",
    "IntEnum": "from enum import IntEnum",
    "auto": "from enum import auto",
    "dataclass": "from dataclasses import dataclass",
    "partial": "from functools import partial",
    "field": "from dataclasses import field",
}
path = sys.argv[1]
s = open(path).read()
tree = ast.parse(s)
lines = s.splitlines()

imports = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
if not imports:
    print("no imports found")
    raise SystemExit(0)
insert_at = max(n.end_lineno for n in imports)

needed = []
for name, imp in MAP.items():
    if not re.search(rf"\b{name}\b", s):
        continue
    if re.search(rf"^from [\w\.]+ import [^\n]*\b{name}\b", s, re.M):
        continue
    if re.search(rf"^import [^\n]*\b{name}\b", s, re.M):
        continue
    needed.append(imp)
if not needed:
    print("nothing needed")
    raise SystemExit(0)
lines[insert_at:insert_at] = needed
txt = "\n".join(lines) + "\n"
open(path, "w").write(txt)
ast.parse(txt)
print("added:", needed)
