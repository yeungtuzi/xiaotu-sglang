"""通用补丁：MUSA 上禁用所有 CUDA-only JIT kernel 的调用条件。

规则：文件内出现 `sglang.kernels.ops` 引用，且某行是条件里的
`    and <expr>.is_cuda`（或 `    and is_cuda()`），就在其后插入 `    and not is_musa()`。
"""
import ast
import pathlib
import shutil

ROOT = pathlib.Path("/home/mccuseradmin/s5000/sgl-0521/sglang/srt")
patched = []

for path in ROOT.rglob("*.py"):
    try:
        s = path.read_text()
    except Exception:
        continue
    if "sglang.kernels.ops" not in s:
        continue
    lines = s.split("\n")
    out = []
    changed = False
    for line in lines:
        out.append(line)
        stripped = line.strip()
        if not stripped.startswith("and "):
            continue
        if not (".is_cuda" in stripped or "is_cuda()" in stripped):
            continue
        if "is_musa" in stripped:
            continue
        # 保持缩进
        indent = line[: len(line) - len(line.lstrip())]
        out.append(f"{indent}and not is_musa()")
        changed = True
    if not changed:
        continue
    new = "\n".join(out)
    if "import is_musa" not in new:
        idx = new.find("\nimport torch")
        insert_at = idx + 1 if idx >= 0 else 0
        new = new[:insert_at] + "\nfrom sglang.srt.utils.common import is_musa" + new[insert_at:]
    try:
        ast.parse(new)
    except SyntaxError:
        print(f"SKIP syntax {path}")
        continue
    shutil.copy(path, str(path) + ".bak_qfn5")
    path.write_text(new)
    patched.append(str(path.relative_to(ROOT)))

print(f"patched {len(patched)} files")
for p in patched[:10]:
    print(" ", p)
