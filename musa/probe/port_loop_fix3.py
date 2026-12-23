"""移植导入修复循环 v3：支持 cannot import / 缺 Env / NameError 三种情形。"""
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


def merge(fork_py, tgt_py):
    if not (os.path.exists(fork_py) and os.path.exists(tgt_py)):
        return False
    r = subprocess.run([PY, MERGE, fork_py, tgt_py], capture_output=True, text=True)
    print("   ", (r.stdout or r.stderr).strip().splitlines()[-1][:100])
    return True


for i in range(40):
    r = subprocess.run(
        [PY, "-c", "import sglang.srt.models.qwen4_exp"],
        capture_output=True, text=True, env=ENV, cwd="/home/mccuseradmin/s5000",
    )
    if r.returncode == 0:
        print(f"[{i}] IMPORT_OK")
        break
    tail = [l for l in r.stderr.strip().splitlines() if l.strip()]
    last = tail[-1] if tail else "?"
    print(f"[{i}] {last[:130]}")

    m = re.search(r"cannot import name '(\w+)' from '([\w.]+)'", last)
    if m:
        name, mod = m.groups()
        rel = mod.replace(".", "/")
        if merge(os.path.join(FORK, rel + ".py"), os.path.join(TGT, rel + ".py")):
            continue
        print("  ! cannot merge", rel)
        break

    m = re.search(r"NameError: name '(\w+)' is not defined", last)
    if m:
        name = m.group(1)
        frames = [l for l in tail if l.strip().startswith("File \"")]
        frame = frames[-1] if frames else ""
        fm = re.search(r'File "([^"]+)", line (\d+)', frame)
        if fm and fm.group(1).startswith(TGT):
            tgt_py = fm.group(1)
            fork_py = tgt_py.replace(TGT, FORK, 1)
            if merge(fork_py, tgt_py):
                continue
        print("  ! cannot locate", name, frame[:80])
        break

    print("UNHANDLED:")
    print("\n".join(tail[-10:]))
    break
