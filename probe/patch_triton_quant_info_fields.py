"""给 0.5.16 的 TritonMoeQuantInfo 补 w2_block_shape（fork 的 mxfp4 方法会传）。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/moe/moe_runner/triton.py"
s = open(p).read()
if "w2_block_shape" in s:
    print("already")
    raise SystemExit(0)
old = "    block_shape: Optional[List[int]] = None\n"
new = ("    block_shape: Optional[List[int]] = None\n"
       "    # QFNMX: fork 的 mxfp4 方法会传 down proj 的 block shape\n"
       "    w2_block_shape: Optional[List[int]] = None\n")
assert old in s, "anchor"
s = s.replace(old, new, 1)
open(p, "w").write(s)
ast.parse(s)
print("w2_block_shape added")
