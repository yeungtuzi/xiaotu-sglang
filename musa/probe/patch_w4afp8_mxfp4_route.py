"""QFNMX_EXPERTS_MXFP4=1 时，W4AFp8Config 的 FusedMoE 走 Mxfp4MoEMethod。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/quantization/w4afp8.py"
s = open(p).read()
if "QFNMX_EXPERTS_MXFP4" in s:
    print("already")
    raise SystemExit(0)
old = """        elif isinstance(layer, FusedMoE):
            return W4AFp8MoEMethod(self)"""
new = """        elif isinstance(layer, FusedMoE):
            import os

            if os.environ.get("QFNMX_EXPERTS_MXFP4", "0") == "1":
                # QFNMX_EXPERTS_MXFP4: 专家是 W4A8_MXFP4_FP8（e2m1 + e8m0 g32），
                # 0.5.16 的 w4afp8 只有 cutlass w4a8（CUDA 专用），改走 fork 的 mxfp4 方法
                from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod

                return Mxfp4MoEMethod(prefix=prefix)
            return W4AFp8MoEMethod(self)"""
assert old in s, "anchor missing"
s = s.replace(old, new, 1)
open(p, "w").write(s)
ast.parse(s)
print("w4afp8 mxfp4 route added")
