"""0.5.16 的 GatedDeltaNet 没有 finalize_fused_in_proj（fork 优化），跳过即可。"""
p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(p).read()
if "QFNMX skip finalize" in s:
    print("already")
    raise SystemExit(0)
old = "                module.finalize_fused_in_proj()"
new = ("                # QFNMX skip finalize: 0.5.16 的 GDN 无 fused in-proj（不改变其计算路径）\n"
       "                _fin = getattr(module, \"finalize_fused_in_proj\", None)\n"
       "                if _fin is not None:\n"
       "                    _fin()")
assert old in s, "anchor missing"
s = s.replace(old, new, 1)
open(p, "w").write(s)
import ast
ast.parse(s)
print("finalize guard added")
