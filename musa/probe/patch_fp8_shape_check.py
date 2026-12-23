"""MUSA 上跳过 FP8 block-quant 形状检查（对齐 fork：layer.tp_group 为 None 时不检查）。"""
p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/quantization/fp8.py"
s = open(p).read()
if "_qfnmx_musa" in s:
    print("already patched")
    raise SystemExit(0)

old = """        skip_block_quant_check: bool = False,
    ):
        tp_size = get_parallel().tp_size"""
new = """        skip_block_quant_check: bool = False,
    ):
        if _qfnmx_musa():
            print_warning_once(
                "MUSA: skip FP8 block-quant shape checks (fork parity: tp_group is None)"
            )
            return
        tp_size = get_parallel().tp_size"""
assert old in s, "anchor missing"
s = s.replace(old, new, 1)

helper = '''def _qfnmx_musa() -> bool:
    try:
        from sglang.srt.utils import is_musa

        return bool(is_musa())
    except Exception:
        return False


'''
idx = s.index("class Fp8Config") if "class Fp8Config" in s else 0
s = s[:idx] + helper + s[idx:]
open(p, "w").write(s)
import ast
ast.parse(s)
print("patched fp8 shape check for MUSA")
