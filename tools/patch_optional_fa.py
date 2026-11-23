"""让 flash_attn_interface（多模态视觉路径）变成可选依赖。"""
import ast, shutil, sys
p = "/h/sgl-musa-0516/python/sglang/srt/layers/attention/vision.py"
src = open(p).read()
if "QFNMX_OPT_FA" in src:
    print("already patched"); sys.exit(0)
old = """if _is_musa:
    from flash_attn_interface import flash_attn_varlen_func"""
new = """if _is_musa:
    try:  # QFNMX_OPT_FA: 纯文本模型不需要 flash_attn_interface
        from flash_attn_interface import flash_attn_varlen_func
    except Exception:
        flash_attn_varlen_func = None"""
if old not in src:
    print("anchor not found"); sys.exit(1)
shutil.copy(p, p + ".bak_qfnmx_fa")
open(p, "w").write(src.replace(old, new, 1))
ast.parse(open(p).read())
print("flash_attn_interface made optional")
