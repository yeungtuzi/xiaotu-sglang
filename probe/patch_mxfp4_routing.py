"""把 W4A8_MXFP4_FP8 专家层路由到 fork 的 Mxfp4MoEMethod。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/quantization/modelopt_quant.py"
s = open(p).read()
if "QFNMX mxfp4 route" in s:
    print("already")
    raise SystemExit(0)
old = """            if quant_algo == "W4A16_NVFP4":
                return ModelOptNvFp4FusedMoEMethod(self.nvfp4a16_config)
            return None

        return None


class ModelOptFp8MoEMethod(FusedMoEMethodBase):"""
new = """            if quant_algo == "W4A16_NVFP4":
                return ModelOptNvFp4FusedMoEMethod(self.nvfp4a16_config)
            if quant_algo == "W4A8_MXFP4_FP8":
                # QFNMX mxfp4 route: MXFP4 专家在 0.5.16 没有实现，
                # 走 fork 的 Mxfp4MoEMethod（e2m1 packed + e8m0 g32）
                from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod

                return Mxfp4MoEMethod(prefix=prefix)
            return None

        return None


class ModelOptFp8MoEMethod(FusedMoEMethodBase):"""
assert old in s, "anchor missing"
s = s.replace(old, new, 1)
open(p, "w").write(s)
ast.parse(s)
print("mxfp4 routing added")
