"""split-K 用 fp32 临时缓冲（bf16 不支持 atomic_add）。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py"
s = open(P).read()
if "_c_arg" in s:
    print("already")
    raise SystemExit(0)

old = """    if _split_k > 1:
        C.zero_()  # atomic 累加需零初值"""
new = """    _c_arg = C
    if _split_k > 1:
        # bf16 不支持 atomic_add -> 用 fp32 临时缓冲累加后回写
        _c_arg = torch.zeros(C.shape, dtype=torch.float32, device=C.device)"""
assert s.count(old) == 1, "zero anchor"
s = s.replace(old, new, 1)

old2 = """        fused_moe_kernel_gptq_awq[grid](
            A,
            B,
            C,"""
new2 = """        fused_moe_kernel_gptq_awq[grid](
            A,
            B,
            _c_arg,"""
assert s.count(old2) == 1, "call anchor"
s = s.replace(old2, new2, 1)

# 调用结束后回写
old3 = """            filter_expert=filter_expert,
            SPLIT_K=_split_k,
            **config,
        )"""
new3 = """            filter_expert=filter_expert,
            SPLIT_K=_split_k,
            **config,
        )
        if _split_k > 1:
            C.copy_(_c_arg)  # fp32 部分和 -> bf16 输出"""
assert s.count(old3) == 1, "tail anchor"
s = s.replace(old3, new3, 1)

open(P, "w").write(s)
ast.parse(s)
print("split-k fp32 buffer applied")
