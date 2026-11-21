"""replay 前做一次 TP barrier（env QFNMX_STEP_SYNC=1），对齐两 rank 相位。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/model_executor/runner_backend/full_cuda_graph_backend.py"
s = open(P).read()
if "QFNMX_STEP_SYNC" in s:
    print("already")
    raise SystemExit(0)
old = "    def _qfnmx_replay_profiled(self"
new = '''    def _qfnmx_step_sync(self):
        # QFNMX_STEP_SYNC: 每步 replay 前对齐两个 TP rank 的相位
        import os as _os_ss

        if _os_ss.environ.get("QFNMX_STEP_SYNC") == "1":
            try:
                self._tp_group.barrier()
            except Exception:
                pass

    def _qfnmx_replay_profiled(self'''
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new, 1)
# 在 replay 钩子里调用
old2 = """        # QFNMX_GRAPH_TIME"""
if old2 in s:
    s = s.replace(old2, """        self._qfnmx_step_sync()
        # QFNMX_GRAPH_TIME""", 1)
else:
    print("WARN: no GRAPH_TIME anchor; 只在定义处加了方法")
open(P, "w").write(s)
ast.parse(s)
print("step sync installed")
