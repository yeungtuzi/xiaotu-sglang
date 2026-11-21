"""QFNMX_DISABLE_PLE=1 时 _prepare_ple_batch 直接返回 None。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(P).read()
if "QFNMX_PLE_PREP_GUARD" in s:
    print("already")
    raise SystemExit(0)
i = s.index("def _prepare_ple_batch(")
j = s.index('"""', i)
k = s.index('"""', j + 3) + 3
guard = '''
    # QFNMX_PLE_PREP_GUARD: 关闭 PLE 时不构造 batch
    import os as _os_pp

    if _os_pp.environ.get("QFNMX_DISABLE_PLE", "0") == "1":
        return None'''
s = s[:k] + guard + s[k:]
open(P, "w").write(s)
ast.parse(s)
print("prepare guard added")
