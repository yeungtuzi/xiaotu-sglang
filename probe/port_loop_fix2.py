"""移植导入修复循环 v2：缺定义→合并符号；缺 Env→从 fork environ 补一行。"""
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

FORK_ENV = os.path.join(FORK, "sglang/srt/environ.py")
TGT_ENV = os.path.join(TGT, "sglang/srt/environ.py")

for i in range(30):
    r = subprocess.run(
        [PY, "-c", "import sglang.srt.models.qwen4_exp"],
        capture_output=True, text=True, env=ENV, cwd="/home/mccuseradmin/s5000",
    )
    if r.returncode == 0:
        print(f"[{i}] IMPORT_OK")
        break
    tail = [l for l in r.stderr.strip().splitlines() if l.strip()]
    last = tail[-1] if tail else "?"
    print(f"[{i}] {last[:140]}")

    m = re.search(r"cannot import name '(\w+)' from '([\w.]+)'", last)
    if m:
        name, mod = m.groups()
        rel = mod.replace(".", "/")
        src_py = os.path.join(FORK, rel + ".py")
        dst_py = os.path.join(TGT, rel + ".py")
        if os.path.exists(src_py) and os.path.exists(dst_py):
            subprocess.run([PY, "/home/mccuseradmin/s5000/probe/merge_missing_symbols.py", src_py, dst_py], check=False)
            continue
        print("  ! cannot merge", rel)
        break

    m = re.search(r"'Envs' object has no attribute '(\w+)'", last)
    if m:
        name = m.group(1)
        fork_env = open(FORK_ENV, encoding="utf-8").read()
        mm = re.search(rf"^(\s*{name} = Env\w+\(.*\))$", fork_env, re.M)
        if not mm:
            print("  ! env not found in fork:", name)
            break
        line = mm.group(1).strip()
        with open(TGT_ENV, "a", encoding="utf-8") as f:
            f.write(f"\nif not hasattr(Envs, \"{name}\"):\n    Envs.{name} = {line.split('=', 1)[1].strip()}\n")
        print("  + env", name)
        continue

    print("UNHANDLED; last 12 lines:")
    print("\n".join(tail[-12:]))
    break
