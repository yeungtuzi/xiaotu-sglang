"""回滚 AR 直方图补丁（恢复原函数）。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/distributed/parallel_state.py"
s = open(P).read()
start = s.find("_QFNMX_AR_HIST = {}")
end = s.find("    # QFNMX_NO_AR")
assert start != -1 and end != -1 and start < end, f"markers {start} {end}"
recovered = s[:start] + "def inplace_all_reduce(tensor: torch.Tensor, group_name: str) -> None:\n" + s[end:]
ast.parse(recovered)
open(P, "w").write(recovered)
print("restored, syntax OK")
