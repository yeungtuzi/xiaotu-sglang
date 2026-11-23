"""dsa_backend.py 里的 deep_gemm 也做成可选（MUSA 上可走非 DeepGEMM 路径）。"""
import ast, shutil, sys
p = "/h/sgl-musa-0516/python/sglang/srt/layers/attention/dsa_backend.py"
src = open(p).read()
if "QFNMX_OPT_DEEPGEMM2" in src:
    print("already patched"); sys.exit(0)
old = """if is_cuda() or is_musa():
    import deep_gemm"""
new = """if is_cuda() or is_musa():
    try:  # QFNMX_OPT_DEEPGEMM2
        import deep_gemm
    except Exception:
        deep_gemm = None"""
if old not in src:
    print("anchor not found"); sys.exit(1)
shutil.copy(p, p + ".bak_qfnmx_dg2")
open(p, "w").write(src.replace(old, new, 1))
ast.parse(open(p).read())
print("dsa_backend deep_gemm optional")
