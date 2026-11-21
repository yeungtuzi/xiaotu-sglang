"""0.5.21：dense linear 在 checkpoint 中是 128x128 块状 FP8（FP8_PB_WO）；
Mxfp4Config 之前对 LinearBase 返回 None → 未量化 bf16 加载 → 位型错读 → 首 token 即乱码。
改为：非 ignore 的 LinearBase 用 Fp8LinearMethod（is_checkpoint_fp8_serialized + block 128）。"""
import ast
import pathlib
import shutil

F = pathlib.Path("/home/mccuseradmin/s5000/sgl-0521/sglang/srt/layers/quantization/mxfp4.py")
s = F.read_text()
if "_qfn_fp8_linear" in s:
    print("already")
    raise SystemExit

anchor = """            elif _is_hip:
                return UnquantizedLinearMethod()
"""
assert s.count(anchor) == 1, s.count(anchor)

new = anchor + """            elif _is_musa:
                # _qfn_fp8_linear: checkpoint 的 dense linear 是块状 FP8（FP8_PB_WO），
                # 必须用 FP8 线性方法加载；否则权重位型被当成 bf16 解读，输出乱码。
                from sglang.srt.layers.quantization.fp8 import Fp8Config

                if getattr(self, "_qfn_linear_cfg", None) is None:
                    self._qfn_linear_cfg = Fp8Config(
                        is_checkpoint_fp8_serialized=True,
                        activation_scheme="dynamic",
                        weight_block_size=[128, 128],
                    )
                _m = self._qfn_linear_cfg.get_quant_method(layer, prefix)
                if _m is not None:
                    return _m
"""
s = s.replace(anchor, new, 1)
shutil.copy(F, str(F) + ".bak_qfn_fp8lin")
F.write_text(s)
ast.parse(s)
print("fp8 linears patched")
