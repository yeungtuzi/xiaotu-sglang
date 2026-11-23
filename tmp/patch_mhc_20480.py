import ast, shutil
p = "/h/sglang-qsa/python/sglang/kernels/ops/layernorm/mhc.py"
src = open(p).read()
if "QFNMX_MHC_20480" in src:
    print("already"); raise SystemExit
old = """            elif hc_hidden_size == 14336:"""
new = """            elif hc_hidden_size == 20480:  # QFNMX_MHC_20480: ds41f 5120 * (hc_mult+1)=4
                hidden_block = 256  # 20480 / 256 = 80
            elif hc_hidden_size == 14336:"""
assert old in src
shutil.copy(p, p + ".bak_qfnmx_mhc")
out = src.replace(old, new, 1)
ast.parse(out)
open(p, "w").write(out)
print("patched mhc 20480")
