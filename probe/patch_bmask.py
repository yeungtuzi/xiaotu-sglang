"""给 gptq_awq kernel 的 b 加载补上 k_mask（对齐上游参考实现）。"""
import ast

p = ("/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/kernels/ops/moe/"
     "fused_moe_triton_kernels.py")
s = open(p).read()
if "QFNMX_BMASK" in s:
    print("already"); raise SystemExit(0)
# 只改 gptq_awq 里那一处（它后面紧跟 use_mxfp4_w4a16 分支）
old = """        b = tl.load(b_ptrs)
        if use_mxfp4_w4a16:"""
new = """        # QFNMX_BMASK: 补上 K 尾部 mask（原先越界读到垃圾内存）
        b = tl.load(b_ptrs, mask=k_mask, other=k_other)
        if use_mxfp4_w4a16:"""
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new, 1)
ast.parse(s)
open(p + ".bmask_bak", "w").write(open(p).read())
open(p, "w").write(s)
print("b mask patch installed")
