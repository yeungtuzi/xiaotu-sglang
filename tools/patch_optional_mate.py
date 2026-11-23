"""让 mate 变成可选依赖：缺失时不阻断 import，仅在真正调用 biased_grouped_topk 时报错。"""
import ast, shutil, sys

p = "/h/sgl-musa-0516/python/sglang/srt/layers/moe/topk.py"
src = open(p).read()
if "QFNMX_OPT_MATE" in src:
    print("already patched"); sys.exit(0)
old = """    try:
        from mate import moe_fused_gate as _musa_moe_fused_gate
    except ImportError:
        raise ImportError("mate is required for the biased grouped topk.")"""
new = """    try:  # QFNMX_OPT_MATE: mate 是可选依赖
        from mate import moe_fused_gate as _musa_moe_fused_gate
    except Exception:
        _musa_moe_fused_gate = None"""
if old not in src:
    print("anchor not found; showing context:")
    i = src.find("mate is required")
    print(src[max(0, i-400):i+120])
    sys.exit(1)
shutil.copy(p, p + ".bak_qfnmx_mate")
open(p, "w").write(src.replace(old, new, 1))
ast.parse(open(p).read())
print("mate made optional")
