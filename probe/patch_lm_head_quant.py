"""lm_head_quant 依赖 fork 的 fp6_lm_head；0.5.16 无此模块 -> 跳过量化（本 checkpoint 不需要）。"""
p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/lm_head_quant.py"
s = open(p).read()
if "QFNMX skip fp6" in s:
    print("already")
    raise SystemExit(0)
old = "    from sglang.srt.layers.fp6_lm_head import quantize_lm_head_to_fp6_b32"
new = ("    try:\n"
       "        from sglang.srt.layers.fp6_lm_head import quantize_lm_head_to_fp6_b32\n"
       "    except ImportError:\n"
       "        # QFNMX skip fp6: 0.5.16 无 fp6_lm_head，本 checkpoint 的 lm_head 也不需要\n"
       "        return None")
if old not in s:
    print("anchor missing")
    raise SystemExit(1)
s = s.replace(old, new, 1)
open(p, "w").write(s)
import ast
ast.parse(s)
print("fp6 guard added")
