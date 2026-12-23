"""让 MXFP4 反量化结果转成 FP8，使 tl.dot 走 FP8 张量核（此前被转成 bf16，退化为 bf16 计算）。"""
p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py"
s = open(p).read()
if "QFNMX_FP8DOT" in s:
    print("already"); raise SystemExit(0)

# 1) kernel 签名加一个 constexpr
old_sig = "    use_mxfp4_w4a16: tl.constexpr,\n"
assert s.count(old_sig) == 1, s.count(old_sig)
s = s.replace(old_sig, old_sig + "    use_a_fp8: tl.constexpr,  # QFNMX_FP8DOT: A 是否已是 FP8（决定 b 转 fp8 还是 bf16）\n", 1)

# 2) 反量化结果的转换目标
old_body = """        if use_mxfp4_w4a16:
            b = (b * b_scale).to(compute_type)"""
assert s.count(old_body) == 1, s.count(old_body)
new_body = """        if use_mxfp4_w4a16:
            # QFNMX_FP8DOT: 权重反量化结果直接转成 FP8，使 tl.dot 走 FP8 张量核
            # （原先转 compute_type=bf16，导致矩阵乘退化为 bf16，"FP8 计算" 名存实亡）
            if use_a_fp8:
                b = (b * b_scale).to(tl.float8e4nv)
            else:
                b = (b * b_scale).to(compute_type)"""
s = s.replace(old_body, new_body, 1)

# 3) 启动处传入
old_launch = "            use_mxfp4_w4a16=_MXFP4_W4A16,\n"
assert s.count(old_launch) == 1, s.count(old_launch)
s = s.replace(old_launch, old_launch + "            use_a_fp8=(A.dtype == torch.float8_e4m3fn),  # QFNMX_FP8DOT\n", 1)

import ast
ast.parse(s)
open(p + ".fp8dot_bak", "w").write(open(p).read())
open(p, "w").write(s)
print("fp8-dot patch installed")
