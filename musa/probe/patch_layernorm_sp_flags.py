"""layernorm_sp_enabled 在 0.5.16 上缺少 flags.sp 字段 -> 视为未启用。"""
p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/layernorm_sp.py"
s = open(p).read()
if "QFNMX layernorm_sp" in s:
    print("already")
    raise SystemExit(0)
old = "    return get_flags().sp.enabled"
new = """    try:
        return get_flags().sp.enabled
    except Exception:  # QFNMX: 0.5.16 的 Flags 没有 sp 字段
        return False"""
n = s.count(old)
s = s.replace(old, new)
open(p, "w").write(s)
import ast
ast.parse(s)
print("patched layernorm_sp_enabled:", n)
