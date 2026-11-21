"""关掉 MUSA 融合 silu+quant 分支。"""
import ast

p = ("/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/moe/"
     "moe_runner/triton_utils/fused_moe.py")
s = open(p).read()
if "QFNMX_NO_FUSE_QUANT" in s:
    print("already"); raise SystemExit(0)
old = "    use_musa_fused_silu_quant = ("
assert s.count(old) == 1, s.count(old)
new = """    import os as _os_nfq

    use_musa_fused_silu_quant = False  # QFNMX_NO_FUSE_QUANT
    if _os_nfq.environ.get("QFNMX_NO_FUSE_QUANT", "1") != "1":
        use_musa_fused_silu_quant = ("""
s = s.replace(old, new, 1)
ast.parse(s)
open(p + ".nfq_bak", "w").write(open(p).read())
open(p, "w").write(s)
print("nofuse quant installed")
