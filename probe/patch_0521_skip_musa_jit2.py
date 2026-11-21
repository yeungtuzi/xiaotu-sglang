"""0.5.21：把所有 `and x.is_cuda` 的 JIT 条件在 MUSA 上禁用（走纯 torch 回退）。"""
import ast
import re

FILES = [
    "/home/mccuseradmin/s5000/sgl-0521/sglang/srt/models/qwen4_exp.py",
    "/home/mccuseradmin/s5000/sgl-0521/sglang/srt/layers/hyperconnection.py",
]

for path in FILES:
    s = open(path).read()
    changed = False
    if "import is_musa" not in s:
        lines = s.split("\n")
        idx = next(
            (i for i, l in enumerate(lines) if l.startswith("import torch")),
            0,
        )
        lines.insert(idx + 1, "from sglang.srt.utils.common import is_musa")
        s = "\n".join(lines)
        changed = True

    # 在该条件块里的 `and x.is_cuda` 之后插入 MUSA 判断
    def add_guard(m):
        return m.group(0) + "\n            and not is_musa()"

    new_s, n = re.subn(r"            and x\.is_cuda\n", add_guard, s)
    if n and "and not is_musa()" not in s:
        s = new_s
        changed = True

    if changed:
        import shutil

        shutil.copy(path, path + ".bak_qfn4")
        open(path, "w").write(s)
        ast.parse(s)
        print(f"patched {path} guards={n}")
    else:
        print(f"no change {path}")
