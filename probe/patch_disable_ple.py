"""QFNMX_DISABLE_PLE=1 时关闭 PLE（0.5.16 的 GDN 后端无 state-slot 机制）。"""
p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(p).read()
if "QFNMX_DISABLE_PLE" in s:
    print("already")
    raise SystemExit(0)
old = "def _has_ple(layer_id, config) -> bool:"
new = '''_QFNMX_PLE_WARNED = [False]


def _has_ple(layer_id, config) -> bool:
    import os as _os

    if _os.environ.get("QFNMX_DISABLE_PLE", "0") == "1":
        if not _QFNMX_PLE_WARNED[0]:
            _QFNMX_PLE_WARNED[0] = True
            print(
                "[QFNMX] PLE 已禁用（0.5.16 的 GDN 后端无 state-slot API）—— 输出会与参考不同",
                flush=True,
            )
        return False
    return _has_ple_impl(layer_id, config)


def _has_ple_impl(layer_id, config) -> bool:'''
assert old in s
s = s.replace(old, new, 1)
open(p, "w").write(s)
import ast
ast.parse(s)
print("PLE switch installed")
