import ast, shutil
p = "/h/sglang-qsa/python/sglang/kernels/ops/attention/dsv4/norm_rope.py"
s = open(p).read()
old = """    if _is_hip or _is_xpu:
        from sglang.kernels.ops.attention.dsv4.rope import (
            apply_rotary_emb_triton,
        )"""
new = """    if _is_hip or _is_xpu or os.environ.get("QFNMX_MUSA_MLA") == "1":  # QFNMX_MUSA_MLA
        from sglang.kernels.ops.attention.dsv4.rope import (
            apply_rotary_emb_triton,
        )"""
if old not in s:
    print("anchor missing"); raise SystemExit
shutil.copy(p, p + ".bak_qfnmx_fusedrope")
out = s.replace(old, new, 1)
ast.parse(out)
open(p, "w").write(out)
print("patched fused_rope_inplace for MUSA")
