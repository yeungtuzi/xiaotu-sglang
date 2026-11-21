"""MoE GEMM 加 split-K（只在 fused_moe_kernel_gptq_awq 内改）。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py"
s = open(P).read()
if "QFNMX_MOE_SPLIT_K" in s:
    print("already")
    raise SystemExit(0)

MARK = "\n@triton.jit\ndef fused_moe_kernel(\n"
assert s.count(MARK) == 1, "marker"
head, tail = s.split(MARK, 1)

def rep(txt, old, new, tag, cnt=1):
    assert txt.count(old) == cnt, f"anchor {tag}: {txt.count(old)}"
    return txt.replace(old, new, cnt)

head = rep(head, """    even_Ks: tl.constexpr,
    filter_expert: tl.constexpr,
):""", """    even_Ks: tl.constexpr,
    filter_expert: tl.constexpr,
    SPLIT_K: tl.constexpr,  # QFNMX_MOE_SPLIT_K
):""", "sig")

head = rep(head, """    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)""", """    pid = tl.program_id(axis=0)
    split_k_id = tl.program_id(axis=1)  # QFNMX_MOE_SPLIT_K
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)""", "pid")

head = rep(head, """    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):""", """    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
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
    for k in range(_k_start, tl.minimum(_k_start + _per, _nk)):""", "loop")

head = rep(head, """    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)""", """    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    if SPLIT_K > 1:
        tl.atomic_add(c_ptrs, accumulator, mask=c_mask)
    else:
        tl.store(c_ptrs, accumulator, mask=c_mask)""", "store")

head = rep(head, """    grid = lambda META: (
        triton.cdiv(sorted_token_ids.shape[0], META["BLOCK_SIZE_M"])
        * triton.cdiv(B.shape[1], META["BLOCK_SIZE_N"]),
    )""", """    _split_k = int(os.environ.get("QFNMX_MOE_SPLIT_K", "1") or 1)
    if _split_k > 1 and A.shape[0] >= 512:
        _split_k = 1  # 只对 decode 生效
    if _split_k > 1:
        C.zero_()  # atomic 累加需要零初值

    grid = lambda META: (
        triton.cdiv(sorted_token_ids.shape[0], META["BLOCK_SIZE_M"])
        * triton.cdiv(B.shape[1], META["BLOCK_SIZE_N"]),
        _split_k,
    )""", "grid")

s = head + MARK + tail
# 6) 传参 SPLIT_K
old_call = """            BLOCK_SIZE_M=config["BLOCK_SIZE_M"],"""
assert s.count(old_call) >= 1
s = s.replace(old_call, """            SPLIT_K=_split_k,
            BLOCK_SIZE_M=config["BLOCK_SIZE_M"],""", 1)
open(P, "w").write(s)
ast.parse(s)
print("split-k applied")
