import ast
F = "/home/mccuseradmin/s5000/sglang-qsa/python/sglang/srt/model_executor/runner_backend/full_cuda_graph_backend.py"
s = open(F).read()
if "musa_graph_arena" in s:
    print("already"); raise SystemExit
anchor = "        with (\n            graph_pool_capture_scope(),"
assert s.count(anchor) == 1, s.count(anchor)
s = s.replace(anchor, "        from sglang.srt.musa_graph_arena import maybe_wrap_graph_ctx\n\n"
                       "        graph_ctx = maybe_wrap_graph_ctx(graph_ctx)\n" + anchor, 1)
open(F, "w").write(s); ast.parse(s); print("patched")
