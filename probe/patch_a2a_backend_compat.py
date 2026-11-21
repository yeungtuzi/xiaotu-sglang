"""moe.a2a backend 的 fork 专有判定方法在 0.5.16 里缺失 -> getattr 兜底。"""
p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/moe/utils.py"
s = open(p).read()
if "QFNMX a2a compat" in s:
    print("already")
    raise SystemExit(0)
old = "    return a2a.is_flashinfer() or a2a.is_pplx() or a2a.is_flashinfer_megamoe()"
new = ("    # QFNMX a2a compat: fork 专有判定方法在 0.5.16 可能不存在\n"
       "    _has = lambda n: bool(getattr(a2a, n, lambda: False)())\n"
       "    return _has(\"is_flashinfer\") or _has(\"is_pplx\") or _has(\"is_flashinfer_megamoe\")")
if old not in s:
    print("anchor missing")
    raise SystemExit(1)
s = s.replace(old, new, 1)
open(p, "w").write(s)
import ast
ast.parse(s)
print("a2a compat patched")
