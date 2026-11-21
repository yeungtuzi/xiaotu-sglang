"""0.5.21 FLA chunk_delta_h：把 initial_state / initial_state_indices 的解引用
包进 constexpr 守卫，避免 prefill（无初始状态）路径在 MUSA 上编译期崩溃。"""
import ast
import pathlib
import shutil

F = pathlib.Path("/home/mccuseradmin/s5000/sgl-0521/sglang/kernels/ops/attention/fla/chunk_delta_h.py")
s = F.read_text()
if "_qfn_guard_init" in s:
    print("already")
    raise SystemExit

old = """    index = tl.load(initial_state_indices + i_n).to(tl.int64)
    # Padded rows carry the -1 sentinel; the decode kernel guards on it
    # (fused_recurrent.py), the chunked extend path did not.
    valid_state = index >= 0
    h0 = initial_state + index * stride_init_state
    ht = initial_state + index * stride_init_state
"""
assert s.count(old) == 1, s.count(old)

new = """    # _qfn_guard_init: 这两条解引用只在有初始状态/原地更新时才需要；prefill 路径
    # 两者都为 None，MUSA 的 Triton 后端会在编译期因 base=None 直接失败。
    if USE_INITIAL_STATE or INPLACE_UPDATE:
        index = tl.load(initial_state_indices + i_n).to(tl.int64)
        # Padded rows carry the -1 sentinel; the decode kernel guards on it
        # (fused_recurrent.py), the chunked extend path did not.
        valid_state = index >= 0
        h0 = initial_state + index * stride_init_state
        ht = initial_state + index * stride_init_state
"""
s = s.replace(old, new, 1)
shutil.copy(F, str(F) + ".bak_qfn_fla2")
F.write_text(s)
ast.parse(s)
print("guarded initial_state deref")
