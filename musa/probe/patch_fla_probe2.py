"""FLA 探针 v2：只统计本请求实际使用的槽位。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/kernels/ops/attention/fla/chunk.py"
s = open(p).read()
if "FLA_STATE_V2" in s:
    print("already"); raise SystemExit(0)
old = """            print(f"[FLA_STATE] shape={tuple(initial_state.shape)} \""""
new = """            _sel = initial_state[initial_state_indices.long()]
            print(f"[FLA_STATE_V2] used_slots={initial_state_indices.tolist()} "
                  f"used_absmax={float(_sel.float().abs().max()):.4e} "
                  f"used_nonzero={int((_sel.float().abs() > 1e-6).sum())}/"
                  f"{_sel.numel()} cu={int(cu_seqlens[-1])}", flush=True)
            print(f"[FLA_STATE] shape={tuple(initial_state.shape)} \""""
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new, 1)
ast.parse(s)
open(p, "w").write(s)
print("fla probe v2 installed")
