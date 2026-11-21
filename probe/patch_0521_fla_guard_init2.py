"""0.5.21 FLA：拆成两个独立的 constexpr 静态分支（or 不会被 Triton 静态折叠）。"""
import ast
import pathlib
import shutil

F = pathlib.Path("/home/mccuseradmin/s5000/sgl-0521/sglang/kernels/ops/attention/fla/chunk_delta_h.py")
s = F.read_text()
old = """    # _qfn_guard_init: 这两条解引用只在有初始状态/原地更新时才需要；prefill 路径
    # 两者都为 None，MUSA 的 Triton 后端会在编译期因 base=None 直接失败。
    if USE_INITIAL_STATE or INPLACE_UPDATE:
        index = tl.load(initial_state_indices + i_n).to(tl.int64)
        # Padded rows carry the -1 sentinel; the decode kernel guards on it
        # (fused_recurrent.py), the chunked extend path did not.
        valid_state = index >= 0
        h0 = initial_state + index * stride_init_state
        ht = initial_state + index * stride_init_state
"""
if old not in s:
    print("anchor missing")
    raise SystemExit

new = """    # _qfn_guard_init: 解引用只在有初始状态/原地更新时才有意义；prefill 路径两者
    # 均为 None，MUSA 的 Triton 后端会在编译期因 base=None 失败。必须写成两个
    # 独立的 constexpr 分支（`A or B` 不会被静态折叠）。
    if USE_INITIAL_STATE:
        index = tl.load(initial_state_indices + i_n).to(tl.int64)
        # Padded rows carry the -1 sentinel; the decode kernel guards on it
        # (fused_recurrent.py), the chunked extend path did not.
        valid_state = index >= 0
        h0 = initial_state + index * stride_init_state
    if INPLACE_UPDATE:
        index_u = tl.load(initial_state_indices + i_n).to(tl.int64)
        ht = initial_state + index_u * stride_init_state
"""
s = s.replace(old, new, 1)
shutil.copy(F, str(F) + ".bak_qfn_fla3")
F.write_text(s)
ast.parse(s)
print("split into two static branches")
