"""split-K：kernel 段改 head，wrapper 段改 tail。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py"
s = open(P).read()
if "QFNMX_MOE_SPLIT_K" in s:
    print("already")
    raise SystemExit(0)
MARK = "\n@triton.jit\ndef fused_moe_kernel(\n"
assert s.count(MARK) == 1
head, tail = s.split(MARK, 1)


def rep(txt, old, new, tag):
    assert txt.count(old) == 1, f"{tag}: {txt.count(old)}"
    return txt.replace(old, new, 1)


def rep_last(txt, old, new, tag):
    assert txt.count(old) >= 1, f"{tag}: 0"
    i = txt.rindex(old)
    return txt[:i] + new + txt[i + len(old):]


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
    # QFNMX_MOE_SPLIT_K
    _nk = tl.cdiv(K, BLOCK_SIZE_K)
    _per = tl.cdiv(_nk, SPLIT_K)
    _k_start = split_k_id * _per
    if SPLIT_K > 1 and _k_start > 0:
        if use_int4_w4a16:
            b_ptrs += _k_start * (BLOCK_SIZE_K // 2) * stride_bk
        else:
            b_ptrs += _k_start * BLOCK_SIZE_K * stride_bk
        a_ptrs += _k_start * BLOCK_SIZE_K * stride_ak
    for k in range(_k_start, tl.minimum(_k_start + _per, _nk)):""", "loop")
head = rep_last(head, """    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)""", """    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    if SPLIT_K > 1:
        tl.atomic_add(c_ptrs, accumulator, mask=c_mask)
    else:
        tl.store(c_ptrs, accumulator, mask=c_mask)""", "store")

tail = rep(tail, """    grid = lambda META: (
        triton.cdiv(sorted_token_ids.shape[0], META["BLOCK_SIZE_M"])
        * triton.cdiv(B.shape[1], META["BLOCK_SIZE_N"]),
    )""", """    _split_k = int(os.environ.get("QFNMX_MOE_SPLIT_K", "1") or 1)
    if _split_k > 1 and A.shape[0] >= 512:
        _split_k = 1  # 只对 decode 生效
    if _split_k > 1:
        C.zero_()  # atomic 累加需零初值

    grid = lambda META: (
        triton.cdiv(sorted_token_ids.shape[0], META["BLOCK_SIZE_M"])
        * triton.cdiv(B.shape[1], META["BLOCK_SIZE_N"]),
        _split_k,
    )""", "grid")
tail = rep(tail, """            filter_expert=filter_expert,
            **config,""", """            filter_expert=filter_expert,
            SPLIT_K=_split_k,
            **config,""", "call")

s = head + MARK + tail
open(P, "w").write(s)
ast.parse(s)
print("split-k applied (kernel+wrapper)")
