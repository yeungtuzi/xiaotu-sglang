"""回滚 step_sync 补丁（先校验后写）。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/model_executor/runner_backend/full_cuda_graph_backend.py"
s = open(P).read()
# 1) 去掉插入的 sync 调用
s2 = s.replace("    _qfnmx_step_sync()\n    graph.replay()", "    graph.replay()")
# 2) 去掉插入的函数块
start = s2.find("_QFNMX_SYNC_GROUP = None")
end = s2.find('def _qfnmx_replay_profiled(graph, tag=""):')
if start != -1 and end != -1 and start < end:
    s2 = s2[:start] + s2[end:]
ast.parse(s2)          # 校验通过才写
open(P, "w").write(s2)
print("restored ok")
