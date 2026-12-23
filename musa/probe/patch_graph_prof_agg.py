"""图 replay 的 kernel 设备时间汇总（按名字累加）。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/model_executor/runner_backend/full_cuda_graph_backend.py"
s = open(P).read()
if "QFNMX_GRAPH_PROF_AGG" in s:
    print("already")
    raise SystemExit(0)

old = """    ev = sorted(
        prof.events(),
        key=lambda e: -(getattr(e, "self_device_time_total", 0) or 0),
    )[:6]
    for e in ev:
        print(f"[QFNMX_GRAPH_PROF] {e.key[:60]:60s} dev={e.self_device_time_total}")"""
new = """    # QFNMX_GRAPH_PROF_AGG: 按 kernel 名汇总设备时间
    import collections as _col

    agg = _col.defaultdict(lambda: [0.0, 0])
    tot = 0.0
    for e in prof.events():
        d = getattr(e, "self_device_time_total", 0) or 0
        if d <= 0:
            continue
        agg[e.key][0] += d
        agg[e.key][1] += 1
        tot += d
    print(f"[QFNMX_GRAPH_PROF_AGG] total_device={tot/1e3:.2f}ms kernels={sum(v[1] for v in agg.values())}", flush=True)
    for k, (d, c) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:16]:
        print(f"   {d/1e3:8.2f}ms n={c:<5d} avg={d/max(c,1):7.1f}us  {k[:62]}", flush=True)"""
assert old in s, "prof agg anchor"
s = s.replace(old, new, 1)
open(P, "w").write(s)
ast.parse(s)
print("agg profiler installed")
