"""给 get_default_config 加调试打印（env QFNMX_MOEDBG=1 时输出实际配置）。"""
import ast

F = "/home/mccuseradmin/s5000/sglang-qsa/python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe_triton_config.py"
s = open(F).read()
if "QFNMX_MOEDBG" in s:
    print("already")
    raise SystemExit

old = '''def get_default_config(*args, **kwargs):
    import os as _os
    _v = _os.environ.get("QFNMX_MOE_CFG", "")'''
new = '''def get_default_config(*args, **kwargs):
    import os as _os
    _cfg_out = _qfnmx_orig_default_config(*args, **kwargs)
    if _os.environ.get("QFNMX_MOEDBG") == "1":
        print(f"[MOECFG] args={args} -> {_cfg_out}", flush=True)
    _v = _os.environ.get("QFNMX_MOE_CFG", "")'''
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new, 1)
old2 = '''    return _qfnmx_orig_default_config(*args, **kwargs)'''
assert s.count(old2) == 1
s = s.replace(old2, '''    return _cfg_out''', 1)
open(F, "w").write(s)
ast.parse(open(F).read())
print("dbg added")
