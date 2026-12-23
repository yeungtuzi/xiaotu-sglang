"""0.5.21 FLA：把初始状态/原地更新的全部逻辑收进各自的 constexpr 分支（块内作用域）。"""
import ast
import pathlib
import shutil

F = pathlib.Path("/home/mccuseradmin/s5000/sgl-0521/sglang/kernels/ops/attention/fla/chunk_delta_h.py")
s = F.read_text()

start = s.index("    # _qfn_guard_init:")
end = s.index("    # main recurrence")
old = s[start:end]

new = '''    # _qfn_guard_init: 解引用初始状态/原地更新目标只在对应 constexpr 分支内有效；
    # prefill 路径两者均为 None，MUSA 的 Triton 后端会在编译期因 base=None 失败。
    if USE_INITIAL_STATE:
        index = tl.load(initial_state_indices + i_n).to(tl.int64)
        # Padded rows carry the -1 sentinel; the decode kernel guards on it
        # (fused_recurrent.py), the chunked extend path did not.
        valid_state = index >= 0
        h0 = initial_state + index * stride_init_state
        h0 = h0 + i_h * V * K
        if valid_state:
            p_h0_1 = tl.make_block_ptr(h0, (V, K), (K, 1), (i_v * BV, 0), (BV, 64), (1, 0))
            b_h1 += tl.load(p_h0_1, boundary_check=(0, 1)).to(tl.float32)
            if K > 64:
                p_h0_2 = tl.make_block_ptr(
                    h0, (V, K), (K, 1), (i_v * BV, 64), (BV, 64), (1, 0)
                )
                b_h2 += tl.load(p_h0_2, boundary_check=(0, 1)).to(tl.float32)
            if K > 128:
                p_h0_3 = tl.make_block_ptr(
                    h0, (V, K), (K, 1), (i_v * BV, 128), (BV, 64), (1, 0)
                )
                b_h3 += tl.load(p_h0_3, boundary_check=(0, 1)).to(tl.float32)
            if K > 192:
                p_h0_4 = tl.make_block_ptr(
                    h0, (V, K), (K, 1), (i_v * BV, 192), (BV, 64), (1, 0)
                )
                b_h4 += tl.load(p_h0_4, boundary_check=(0, 1)).to(tl.float32)

    if INPLACE_UPDATE:
        index_u = tl.load(initial_state_indices + i_n).to(tl.int64)
        ht = initial_state + index_u * stride_init_state
        ht = ht + i_h * V * K

    if TRACK_STATE:
        i_track = tl.load(track_chunk_idx + i_n).to(tl.int32)
        p_track_base = track_state + (i_n * stride_track_state + i_h * V * K).to(
            tl.int64
        )
    else:
        i_track = -1
        p_track_base = track_state

'''
s = s[:start] + new + s[end:]
shutil.copy(F, str(F) + ".bak_qfn_fla4")
F.write_text(s)
ast.parse(s)
print("restructured initial-state block")
