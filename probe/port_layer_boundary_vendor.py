"""layer_boundary 双树冲突解决：恢复 0.5.21 原生包；fork 的包 vendor 成 layer_boundary_qsa。"""
import os
import shutil
import subprocess

TGT = "/home/mccuseradmin/s5000/sgl-0521"
FORK = "/home/mccuseradmin/s5000/sglang-qsa/python"
EXTRACT = "/home/mccuseradmin/s5000/tmp/wheel_extract"
REL = "sglang/srt/layers/layer_boundary"
VENDOR = "sglang/srt/layers/layer_boundary_qsa"

tgt_pkg = os.path.join(TGT, REL)
src_pkg = os.path.join(EXTRACT, REL)
assert os.path.isdir(src_pkg), f"extract missing {src_pkg}"

# 1) 恢复 0.5.21 原生包
if os.path.isdir(tgt_pkg):
    shutil.rmtree(tgt_pkg)
shutil.copytree(src_pkg, tgt_pkg)
print("restored", tgt_pkg)

# 2) fork 包 vendor 到新名字
fork_pkg = os.path.join(FORK, REL)
vendor_pkg = os.path.join(TGT, VENDOR)
if os.path.isdir(vendor_pkg):
    shutil.rmtree(vendor_pkg)
shutil.copytree(fork_pkg, vendor_pkg, ignore=shutil.ignore_patterns("__pycache__"))
print("vendored", vendor_pkg)

# 3) 包内自引用改名为新包名
for root, _dirs, files in os.walk(vendor_pkg):
    for f in files:
        if not f.endswith(".py"):
            continue
        p = os.path.join(root, f)
        s = open(p, encoding="utf-8").read()
        ns = s.replace("sglang.srt.layers.layer_boundary", "sglang.srt.layers.layer_boundary_qsa")
        if ns != s:
            open(p, "w", encoding="utf-8").write(ns)

# 4) 移植文件里的导入指向 vendored 包
for rel in ("sglang/srt/models/qwen4_exp.py", "sglang/srt/layers/hyperconnection.py"):
    p = os.path.join(TGT, rel)
    s = open(p, encoding="utf-8").read()
    ns = s.replace("sglang.srt.layers.layer_boundary", "sglang.srt.layers.layer_boundary_qsa")
    if ns != s:
        open(p, "w", encoding="utf-8").write(ns)
        print("rewired", rel)

r = subprocess.run(
    ["/root/.virtualenvs/sglang-default/bin/python", "-c", "import sglang.srt.models.qwen2; print('QWEN2_OK')"],
    capture_output=True, text=True,
    env={**os.environ, "PYTHONPATH": f"/home/mccuseradmin/s5000/pylibs:{TGT}", "MUSA_VISIBLE_DEVICES": "0"},
    cwd="/home/mccuseradmin/s5000",
)
print("qwen2 import:", r.stdout.strip() or r.stderr.strip().splitlines()[-1][:120])
