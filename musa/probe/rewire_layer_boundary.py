"""把已修改/拷贝进来的文件里对 layer_boundary 的引用重定向到 vendored layer_boundary_qsa。
判据：文件内容与 wheel 原生版本不同（说明是我们拷贝/合并过的）。"""
import hashlib
import os
import zipfile

TGT = "/home/mccuseradmin/s5000/sgl-0521"
WHEEL = "/home/mccuseradmin/s5000/wheels/sglang-0.5.21-cp310-cp310-manylinux_2_34_x86_64.whl"
NEEDLE = "sglang.srt.layers.layer_boundary"

z = zipfile.ZipFile(WHEEL)
originals = {}
for n in z.namelist():
    if n.endswith(".py"):
        originals[n] = hashlib.md5(z.read(n)).hexdigest()

changed, skipped = [], []
for root, dirs, files in os.walk(os.path.join(TGT, "sglang")):
    dirs[:] = [d for d in dirs if d != "__pycache__"]
    for f in files:
        if not f.endswith(".py"):
            continue
        p = os.path.join(root, f)
        rel = os.path.relpath(p, TGT)
        s = open(p, encoding="utf-8", errors="ignore").read()
        if NEEDLE not in s or "layer_boundary_qsa" in s:
            continue
        digest = hashlib.md5(s.encode("utf-8")).hexdigest()
        if originals.get(rel) == digest:
            skipped.append(rel)          # 原生文件，保持不动
            continue
        ns = s.replace(NEEDLE, "sglang.srt.layers.layer_boundary_qsa")
        open(p, "w", encoding="utf-8").write(ns)
        changed.append(rel)

print(f"rewired {len(changed)} files; kept native {len(skipped)}")
for r in changed[:10]:
    print("  +", r)
