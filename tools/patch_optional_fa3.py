"""dsa_backend 的 MUSA 分支：FA3 三级回退全失败时，允许 import 继续（DSA 路径才会真正用到）。"""
import ast, shutil, sys
p = "/h/sgl-musa-0516/python/sglang/srt/layers/attention/dsa_backend.py"
src = open(p).read()
if "QFNMX_OPT_FA3" in src:
    print("already patched"); sys.exit(0)
old = """elif _is_musa:
    try:
        from flash_attn_3.interface import flash_attn_varlen_func
    except ImportError:
        try:
            from flash_attn import flash_attn_varlen_func
        except ImportError:
            from sgl_kernel.flash_attn import flash_attn_varlen_func"""
new = """elif _is_musa:
    try:  # QFNMX_OPT_FA3
        from flash_attn_3.interface import flash_attn_varlen_func
    except Exception:
        try:
            from flash_attn import flash_attn_varlen_func
        except Exception:
            try:
                from sgl_kernel.flash_attn import flash_attn_varlen_func
            except Exception:
                flash_attn_varlen_func = None"""
if old not in src:
    print("anchor not found"); sys.exit(1)
shutil.copy(p, p + ".bak_qfnmx_fa3")
open(p, "w").write(src.replace(old, new, 1))
ast.parse(open(p).read())
print("FA3 optional in dsa_backend")
