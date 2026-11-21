"""在 chunk_gated_delta_rule_fwd 入口打印 initial_state 形状/幅值/stride。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/kernels/ops/attention/fla/chunk.py"
s = open(p).read()
if "QFNMX_FLA_STATE_PROBE" in s:
    print("already"); raise SystemExit(0)
old = """    g = chunk_local_cumsum("""
new = """    try:  # QFNMX_FLA_STATE_PROBE
        import os as _o

        if _o.environ.get("QFNMX_FLA_STATE_PROBE", "0") == "1" and initial_state is not None:
            _mx = float(initial_state.float().abs().max())
            _nz = int((initial_state.float().abs() > 1e-6).sum())
            print(f"[FLA_STATE] shape={tuple(initial_state.shape)} "
                  f"stride={initial_state.stride()} absmax={_mx:.4e} nonzero={_nz} "
                  f"idx_max={int(initial_state_indices.max())} "
                  f"cu={None if cu_seqlens is None else int(cu_seqlens[-1])}", flush=True)
    except Exception as _e:
        print(f"[FLA_STATE] probe failed {_e}", flush=True)

    g = chunk_local_cumsum("""
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new, 1)
ast.parse(s)
open(p, "w").write(s)
print("fla state probe installed")
