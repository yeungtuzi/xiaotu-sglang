"""MoE GEMM 加 split-K（decode 用，env 门控 QFNMX_MOE_SPLIT_K）。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py"
s = open(P).read()
if "QFNMX_MOE_SPLIT_K" in s:
    print("already")
    raise SystemExit(0)

# 1) kernel 签名
old_sig = """    even_Ks: tl.constexpr,
    filter_expert: tl.constexpr,
):"""
new_sig = """    even_Ks: tl.constexpr,
    filter_expert: tl.constexpr,
    SPLIT_K: tl.constexpr,  # QFNMX_MOE_SPLIT_K
):"""
assert s.count(old_sig) == 1, "sig anchor"
s = s.replace(old_sig, new_sig, 1)

# 2) pid -> split id
old_pid = """    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)"""
new_pid = """    pid = tl.program_id(axis=0)
    split_k_id = tl.program_id(axis=1)  # QFNMX_MOE_SPLIT_K
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)"""
assert s.count(old_pid) == 1, "pid anchor"
s = s.replace(old_pid, new_pid, 1)

# 3) K 循环改为 split 范围 + 指针预推进
old_loop = """    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):"""
new_loop = """    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    # QFNMX_MOE_SPLIT_K: 每个 program 只处理 K 的一段
    _nk = tl.cdiv(K, BLOCK_SIZE_K)
    _per = tl.cdiv(_nk, SPLIT_K)
    _k_start = split_k_id * _per
    if SPLIT_K > 1 and _k_start > 0:
        a_ptrs += _k_start * BLOCK_SIZE_K * stride_ak
        if use_int4_w4a16:
            b_ptrs += _k_start * (BLOCK_SIZE_K // 2) * stride_bk
        else:
            b_ptrs += _k_start * BLOCK_SIZE_K * stride_bk
    for k in range(_k_start, tl.minimum(_k_start + _per, _nk)):"""
assert s.count(old_loop) == 1, "loop anchor"
s = s.replace(old_loop, new_loop, 1)

# 4) 写回：SPLIT_K>1 用 atomic
old_store = """    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)"""
new_store = """    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    if SPLIT_K > 1:
        tl.atomic_add(c_ptrs, accumulator, mask=c_mask)
    else:
        tl.store(c_ptrs, accumulator, mask=c_mask)"""
assert s.count(old_store) == 1, "store anchor"
s = s.replace(old_store, new_store, 1)

# 5) grid 增加第二维
old_grid = """    grid = lambda META: (
        triton.cdiv(sorted_token_ids.shape[0], META["BLOCK_SIZE_M"])
        * triton.cdiv(B.shape[1], META["BLOCK_SIZE_N"]),
    )"""
new_grid = """    _split_k = int(os.environ.get("QFNMX_MOE_SPLIT_K", "1") or 1)
    if _split_k > 1 and A.shape[0] >= 512:
        _split_k = 1  # 只对 decode 生效

    grid = lambda META: (
        triton.cdiv(sorted_token_ids.shape[0], META["BLOCK_SIZE_M"])
        * triton.cdiv(B.shape[1], META["BLOCK_SIZE_N"]),
        _split_k,
    )"""
assert s.count(old_grid) == 1, "grid anchor"
s = s.replace(old_grid, new_grid, 1)

open(P, "w").write(s)
ast.parse(s)
print("split-k patch applied（还需补 zero_ 与实参）")
