"""QFNMX_SUMRED_TORCH=1 时强制走 torch.compile 求和（不做 triton）。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py"
s = open(p).read()
if "QFNMX_SUMRED_TORCH" in s:
    print("already"); raise SystemExit(0)
old = """def _use_moe_sum_reduce_torch_compile(num_tokens: int) -> bool:
    return num_tokens <= 32 and not is_batch_invariant_mode_enabled()"""
new = """def _use_moe_sum_reduce_torch_compile(num_tokens: int) -> bool:
    import os as _osr

    if _osr.environ.get("QFNMX_SUMRED_TORCH") == "1":  # QFNMX_SUMRED_TORCH
        return True
    return num_tokens <= 32 and not is_batch_invariant_mode_enabled()"""
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new, 1)
ast.parse(s)
open(p, "w").write(s)
print("sumred patch installed")
