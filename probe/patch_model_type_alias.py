"""让 0.5.16 的 qwen3_5.py 把 qwen4_exp_text 当作 qwen3_5_moe_text 处理。"""
p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen3_5.py"
s = open(p).read()
if "qwen4_exp_text" in s:
    print("already patched")
    raise SystemExit(0)
n = 0
s2 = s.replace(
    'config.model_type == "qwen3_5_moe_text"',
    'config.model_type in ("qwen3_5_moe_text", "qwen4_exp_text")',
)
n = s2.count('"qwen4_exp_text"')
open(p, "w").write(s2)
import ast
ast.parse(s2)
print("patched occurrences:", n)
