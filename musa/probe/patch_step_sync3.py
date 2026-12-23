"""replay() 开头做 TP barrier（env QFNMX_STEP_SYNC=1）。先校验后写。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/model_executor/runner_backend/full_cuda_graph_backend.py"
s = open(P).read()
if "QFNMX_STEP_SYNC" in s:
    print("already")
    raise SystemExit(0)
marker = "    def replay(\n"
assert s.count(marker) == 1, s.count(marker)
ins = (
    "    def replay(\n"
    "        # QFNMX_STEP_SYNC: 每步对齐两个 TP rank（诊断用）\n"
    "        import os as _os_ss\n"
    "        import torch.distributed as _dist_ss\n"
    "\n"
    "        if _os_ss.environ.get(\"QFNMX_STEP_SYNC\") == \"1\":\n"
    "            try:\n"
    "                _dist_ss.barrier()\n"
    "            except Exception:\n"
    "                pass\n"
)
s2 = s.replace(marker, ins, 1)
ast.parse(s2)
open(P, "w").write(s2)
print("step sync installed (validated)")
