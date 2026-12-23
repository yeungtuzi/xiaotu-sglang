"""打印 Mxfp4MoEMethod.apply 的实参与权重 dtype（一次）。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/quantization/mxfp4.py"
s = open(p).read()
if "QFNMX_DBG_APPLY" in s:
    print("already")
    raise SystemExit(0)
old = """        quant_info = TritonMoeQuantInfo("""
new = """        # QFNMX_DBG_APPLY
        if not getattr(self, "_qfnmx_dbg", False):
            self._qfnmx_dbg = True
            try:
                from sglang.kernels.ops.moe import (
                    fused_moe_triton_kernels as _fk,
                )

                print(
                    "[QFNMX_DBG_APPLY] "
                    f"w13={layer.w13_weight.dtype} w2={layer.w2_weight.dtype} "
                    f"s13={None if getattr(layer, 'w13_weight_scale', None) is None else layer.w13_weight_scale.dtype} "
                    f"backend={getattr(layer, '_mxfp4_backend', None)} "
                    f"flag={getattr(_fk, '_MXFP4_W4A16', 'NA')}",
                    flush=True,
                )
            except Exception as e:
                print(f"[QFNMX_DBG_APPLY] failed: {e}", flush=True)
        quant_info = TritonMoeQuantInfo("""
assert old in s, "anchor"
s = s.replace(old, new, 1)
open(p, "w").write(s)
ast.parse(s)
print("apply debug added")
