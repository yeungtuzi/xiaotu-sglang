"""QFNMX_DISABLE_PLE=1 时让 _has_ple_impl 恒 False（层构造阶段就不建 PLE）。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(P).read()
if "QFNMX_PLE_LAYER_OFF" in s:
    print("already")
    raise SystemExit(0)
old = "def _has_ple_impl(layer_id, config) -> bool:"
new = '''def _has_ple_impl(layer_id, config) -> bool:
    """QFNMX_PLE_LAYER_OFF: 环境变量关闭时，层构造阶段就不建 PLE。"""
    import os as _os_pl

    if _os_pl.environ.get("QFNMX_DISABLE_PLE", "0") == "1":
        return False'''
assert old in s, "anchor"
s = s.replace(old, new, 1)
open(P, "w").write(s)
ast.parse(s)
print("layer-level PLE off switch added")
