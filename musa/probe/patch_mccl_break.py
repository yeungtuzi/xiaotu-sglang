"""在 MCCL 集合通信处插入可断图标记（MCCL 不能被 capture）。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/distributed/parallel_state.py"
s = open(P).read()
if "QFNMX_MCCL_BREAK" in s:
    print("already")
    raise SystemExit(0)

helper = '''

# ================= QFNMX_MCCL_BREAK =================
_QFNMX_BREAK_FN = None


def _qfnmx_break_point():
    """MUSA: MCCL 集合通信无法被 CUDA graph 捕获，捕获时在此断开成 eager。"""
    global _QFNMX_BREAK_FN
    if _QFNMX_BREAK_FN is None:
        try:
            from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
                break_graph as _bg,
            )

            _QFNMX_BREAK_FN = _bg
        except Exception:
            _QFNMX_BREAK_FN = False
    if _QFNMX_BREAK_FN:
        _QFNMX_BREAK_FN()
# =============== end QFNMX_MCCL_BREAK ===============
'''
s = s + helper

old = """def inplace_all_reduce(tensor: torch.Tensor, group_name: str) -> None:"""
assert old in s, "inplace_all_reduce anchor"
new = """def inplace_all_reduce(tensor: torch.Tensor, group_name: str) -> None:
    _qfnmx_break_point()  # QFNMX_MCCL_BREAK"""
s = s.replace(old, new, 1)

# 也覆盖 outplace all_reduce
for anchor in [
    "def all_reduce(tensor: torch.Tensor, group_name: str) -> torch.Tensor:",
]:
    if anchor in s:
        s = s.replace(anchor, anchor + "\n    _qfnmx_break_point()  # QFNMX_MCCL_BREAK", 1)
        break
open(P, "w").write(s)
ast.parse(s)
print("mccl break inserted")
