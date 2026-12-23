"""给 0.5.16 的 Fp8Config 补 weight_dtype 形参（fork 的 modelopt_quant 会传）。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/quantization/fp8.py"
s = open(P).read()
if "QFNMX_WEIGHT_DTYPE" in s:
    print("already")
    raise SystemExit(0)
old = """        use_mxfp8: bool = False,
        is_fp4_experts: bool = False,
    ) -> None:"""
new = """        use_mxfp8: bool = False,
        is_fp4_experts: bool = False,
        weight_dtype: Optional[object] = None,  # QFNMX_WEIGHT_DTYPE
    ) -> None:"""
assert old in s, "sig anchor"
s = s.replace(old, new, 1)
old2 = """        # DSV4 mxfp4-packed (True) vs converted FP8 (False); injected by"""
new2 = """        # QFNMX_WEIGHT_DTYPE: fork 的 block-FP8 会声明权重编码（e4m3/e3m4）
        self.weight_dtype = weight_dtype
        # DSV4 mxfp4-packed (True) vs converted FP8 (False); injected by"""
assert old2 in s, "body anchor"
s = s.replace(old2, new2, 1)
open(P, "w").write(s)
ast.parse(s)
print("weight_dtype added")
