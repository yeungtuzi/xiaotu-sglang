"""诊断：QFNMX_NO_AR=1 时 inplace_all_reduce 直接返回（只用于测时）。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/distributed/parallel_state.py"
s = open(P).read()
if "QFNMX_NO_AR" in s:
    print("already")
    raise SystemExit(0)
old = """def inplace_all_reduce(tensor: torch.Tensor, group_name: str) -> None:
    # QFNMX_AR_TRACE"""
new = """def inplace_all_reduce(tensor: torch.Tensor, group_name: str) -> None:
    # QFNMX_NO_AR: 诊断用，跳过真实归约（输出会错，仅测时）
    import os as _os_noar

    if _os_noar.environ.get("QFNMX_NO_AR") == "1":
        return
    # QFNMX_AR_TRACE"""
assert old in s, "anchor"
s = s.replace(old, new, 1)
open(P, "w").write(s)
ast.parse(open(P).read())
print("no_ar installed")
