"""图模式下 decode replay 的 CPU/GPU 时间线剖析。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/model_executor/runner_backend/full_cuda_graph_backend.py"
s = open(P).read()
if "QFNMX_GRAPH_PROF" in s:
    print("already")
    raise SystemExit(0)

helper = '''

# ================= QFNMX_GRAPH_PROF =================
_QFNMX_GP = {"n": 0, "done": False}


def _qfnmx_replay_profiled(graph, tag=""):
    """replay 同时统计 CPU/GPU 时间线（前 8 次里的第 5 次做一次 profiler）。"""
    import os
    import time

    import torch

    _QFNMX_GP["n"] += 1
    n = _QFNMX_GP["n"]
    if os.environ.get("QFNMX_GRAPH_PROF", "0") != "1":
        graph.replay()
        return
    do_prof = n == 5 and not _QFNMX_GP["done"]
    if not do_prof:
        t0 = time.perf_counter()
        ev0 = torch.musa.Event(enable_timing=True)
        ev1 = torch.musa.Event(enable_timing=True)
        ev0.record()
        graph.replay()
        ev1.record()
        torch.musa.synchronize()
        wall = (time.perf_counter() - t0) * 1e3
        gpu = ev0.elapsed_time(ev1)
        if n % 5 == 0:
            print(
                f"[QFNMX_GRAPH_TIME] replay#{n} wall={wall:.1f}ms gpu={gpu:.1f}ms cpu={wall-gpu:.1f}ms",
                flush=True,
            )
        return
    _QFNMX_GP["done"] = True
    from torch.profiler import ProfilerActivity, profile

    acts = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
    with profile(activities=acts, record_shapes=False) as prof:
        graph.replay()
        torch.musa.synchronize()
    print("[QFNMX_GRAPH_PROF] === top by CUDA self time ===", flush=True)
    tbl = prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=18)
    print(tbl, flush=True)
    print("[QFNMX_GRAPH_PROF] === top by CPU self time ===", flush=True)
    tbl2 = prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=14)
    print(tbl2, flush=True)
    ev = sorted(
        prof.events(),
        key=lambda e: -(getattr(e, "self_device_time_total", 0) or 0),
    )[:6]
    for e in ev:
        print(f"[QFNMX_GRAPH_PROF] {e.key[:60]:60s} dev={e.self_device_time_total}")
# =============== end QFNMX_GRAPH_PROF ===============
'''
s = s + helper

old = """        with graph_ctx(**_qfnmx_gkw, capture_error_mode="relaxed"):
                    out = forward_fn()"""
assert old in s
s = s.replace(
    old, old, 1
)  # no-op keep; we need the replay site instead
# replay 站点
import re

m = re.search(r"\n(\s+)graph\.replay\(\)", s)
assert m, "replay site not found"
indent = m.group(1)
s = s.replace(
    f"\n{indent}graph.replay()",
    f"\n{indent}_qfnmx_replay_profiled(graph)  # QFNMX_GRAPH_PROF",
    1,
)
open(P, "w").write(s)
ast.parse(s)
print("graph prof installed")
