"""补 0.5.16 缺失的 _QWEN3_5_MOE_TEXT_MODEL_TYPES 常量（fork 的 _qwen3_5_is_moe 依赖）。"""
p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen3_5.py"
s = open(p).read()
if "_QWEN3_5_MOE_TEXT_MODEL_TYPES =" in s:
    print("already present")
    raise SystemExit(0)
const = '_QWEN3_5_MOE_TEXT_MODEL_TYPES = ("qwen3_5_moe_text", "qwen4_exp_text")\n'
i = s.index("class Qwen3_5LinearDecoderLayer")
s = s[:i] + const + "\n" + s[i:]
open(p, "w").write(s)
import ast
ast.parse(s)
print("constant added")
