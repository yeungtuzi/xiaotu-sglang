"""回滚 step_sync（先校验后写）。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/model_executor/runner_backend/full_cuda_graph_backend.py"
s = open(P).read()
start = s.find("    # QFNMX_STEP_SYNC: 每步对齐两个 TP rank（诊断）\n")
end = s.find("    _QFNMX_GP" if "    _QFNMX_GP" in s else "    graph.replay()")
if start != -1:
    # 删除插入块：从 marker 到其后的 'pass\n' 结束
    block_end = s.find("            pass\n", start)
    assert block_end != -1, "block end"
    s2 = s[:start] + s[block_end + len("            pass\n"):]
else:
    s2 = s
ast.parse(s2)
open(P, "w").write(s2)
print("step_sync reverted" if start != -1 else "nothing to revert")
