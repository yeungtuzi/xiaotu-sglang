"""迭代修复移植后的导入错误：把 fork 中缺失的顶层定义合并进 0.5.21。"""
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

for i in range(20):
    r = subprocess.run(
        [PY, "-c", "import sglang.srt.models.qwen4_exp"],
        capture_output=True, text=True, env=ENV, cwd="/home/mccuseradmin/s5000",
    )
    if r.returncode == 0:
        print(f"[{i}] IMPORT_OK")
        break
    tail = [l for l in r.stderr.strip().splitlines() if l.strip()]
    last = tail[-1] if tail else "?"
    print(f"[{i}] {last[:150]}")
    m = re.search(r"cannot import name '(\w+)' from '([\w.]+)'", last)
    if not m:
        print("UNHANDLED; last 12 lines:")
        print("\n".join(tail[-12:]))
        break
    name, mod = m.groups()
    rel = mod.replace(".", "/")
    src_py = os.path.join(FORK, rel + ".py")
    dst_py = os.path.join(TGT, rel + ".py")
    if not os.path.exists(src_py):
        print(f"  ! no fork source for {mod}")
        break
    if not os.path.exists(dst_py):
        print(f"  ! no target file {dst_py}")
        break
    subprocess.run([PY, "probe/merge_missing_defs.py", src_py, dst_py], check=False)
