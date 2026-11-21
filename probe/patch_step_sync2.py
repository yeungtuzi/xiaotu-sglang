"""replay 前 TP barrier（env QFNMX_STEP_SYNC=1），对齐两 rank 相位。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/model_executor/runner_backend/full_cuda_graph_backend.py"
s = open(P).read()
if "QFNMX_STEP_SYNC" in s:
    print("already")
    raise SystemExit(0)
old = """def _qfnmx_replay_profiled(graph, tag=""):"""
new = '''_QFNMX_SYNC_GROUP = None


def _qfnmx_step_sync():
    # QFNMX_STEP_SYNC: 每步对齐两个 TP rank 的相位（减少 AR 自旋）
    import os as _os_ss

    if _os_ss.environ.get("QFNMX_STEP_SYNC") != "1":
        return
    global _QFNMX_SYNC_GROUP
    if _QFNMX_SYNC_GROUP is None:
        try:
            from sglang.srt.distributed.parallel_state import get_tp_group

            _QFNMX_SYNC_GROUP = get_tp_group().device_group
        except Exception:
            _QFNMX_SYNC_GROUP = False
    if _QFNMX_SYNC_GROUP:
        import torch.distributed as _dist_ss

        _dist_ss.barrier(group=_QFNMX_SYNC_GROUP)


def _qfnmx_replay_profiled(graph, tag=""):'''
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new, 1)
old2 = """    graph.replay()"""
assert s.count(old2) >= 1, s.count(old2)
s = s.replace(old2, """    _qfnmx_step_sync()
    graph.replay()""", 1)
open(P, "w").write(s)
ast.parse(s)
print("step sync installed")
