"""为 0.5.21 的 linear.py 补 get_group_rank_size 导入（fork 定义在 distributed/utils.py）。"""
import os
import subprocess

PY = "/root/.virtualenvs/sglang-default/bin/python"
TGT = "/home/mccuseradmin/s5000/sgl-0521"
FORK = "/home/mccuseradmin/s5000/sglang-qsa/python"
REL_U = "sglang/srt/distributed/utils.py"
REL_L = "sglang/srt/layers/linear.py"

u_t, u_f = os.path.join(TGT, REL_U), os.path.join(FORK, REL_U)
r = subprocess.run([PY, "/home/mccuseradmin/s5000/probe/merge_missing_symbols.py", u_f, u_t],
                   capture_output=True, text=True)
print((r.stdout or r.stderr).strip().splitlines()[-1][:100])

p = os.path.join(TGT, REL_L)
s = open(p, encoding="utf-8").read()
line = "from sglang.srt.distributed.utils import get_group_rank_size\n"
if line in s:
    print("already imported")
else:
    lines = s.split("\n")
    last = 0
    for i, l in enumerate(lines[:200]):
        if l.startswith("import ") or l.startswith("from "):
            last = i
    lines.insert(last + 1, line.rstrip())
    open(p, "w", encoding="utf-8").write("\n".join(lines))
    print("import added to linear.py")
