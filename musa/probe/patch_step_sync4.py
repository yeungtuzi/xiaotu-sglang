"""在 _qfnmx_replay_profiled 开头做 TP barrier（env QFNMX_STEP_SYNC=1）。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/model_executor/runner_backend/full_cuda_graph_backend.py"
s = open(P).read()
if "QFNMX_STEP_SYNC" in s:
    print("already")
    raise SystemExit(0)
marker = 'def _qfnmx_replay_profiled(graph, tag=""):\n'
assert s.count(marker) == 1, s.count(marker)
body_start = s.index(marker) + len(marker)
ins = (
    "    # QFNMX_STEP_SYNC: 每步对齐两个 TP rank（诊断）\n"
    "    import os as _os_ss\n"
    "\n"
    "    if _os_ss.environ.get(\"QFNMX_STEP_SYNC\") == \"1\":\n"
    "        try:\n"
    "            import torch.distributed as _d_ss\n"
    "\n"
    "            _d_ss.barrier()\n"
    "        except Exception:\n"
    "            pass\n"
)
s2 = s[:body_start] + ins + s[body_start:]
ast.parse(s2)
open(P, "w").write(s2)
print("step sync installed (validated)")
