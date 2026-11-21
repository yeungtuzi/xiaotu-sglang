"""MUSA: 图捕获用 relaxed 模式（捕获期允许分配）。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/model_executor/runner_backend/full_cuda_graph_backend.py"
s = open(P).read()
if "QFNMX_GRAPH_RELAXED" in s:
    print("already")
    raise SystemExit(0)

old = """        with graph_ctx(cuda_graph=graph, pool=self._pool, stream=self._capture_stream):
            out = forward_fn()"""
new = """        _qfnmx_gkw = dict(
            cuda_graph=graph, pool=self._pool, stream=self._capture_stream
        )
        import os as _os_rel

        if _os_rel.environ.get("QFNMX_GRAPH_RELAXED", "1") == "1":
            # QFNMX_GRAPH_RELAXED: MUSA 捕获期默认禁止任何分配，relaxed 模式放行
            try:
                with graph_ctx(**_qfnmx_gkw, capture_error_mode="relaxed"):
                    out = forward_fn()
            except TypeError:
                with graph_ctx(**_qfnmx_gkw):
                    out = forward_fn()
        else:
            with graph_ctx(**_qfnmx_gkw):
                out = forward_fn()"""
assert old in s, "graph ctx anchor"
s = s.replace(old, new, 1)
open(P, "w").write(s)
ast.parse(s)
print("graph relaxed installed")
