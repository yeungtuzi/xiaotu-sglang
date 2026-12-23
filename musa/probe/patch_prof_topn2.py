"""profiling top-16 -> top-40（注释放冒号后，先校验后写）。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/model_executor/runner_backend/full_cuda_graph_backend.py"
s = open(P).read()
if "QFNMX_PROF_TOPN" in s:
    print("already")
    raise SystemExit(0)
old = "sorted(agg.items(), key=lambda kv: -kv[1][0])[:16]:"
assert s.count(old) == 1
s2 = s.replace(old, "sorted(agg.items(), key=lambda kv: -kv[1][0])[:40]:  # QFNMX_PROF_TOPN", 1)
ast.parse(s2)
open(P, "w").write(s2)
print("topn -> 40 ok")
