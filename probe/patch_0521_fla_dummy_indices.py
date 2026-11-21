"""0.5.21 FLA: initial_state_indices 为 None 时内核仍无条件 load（MUSA 编译期崩），
启动点补一个全 0 int32 的 dummy（USE_INITIAL_STATE=False 时其值不被使用）。"""
import ast
import pathlib
import shutil

F = pathlib.Path("/home/mccuseradmin/s5000/sgl-0521/sglang/kernels/ops/attention/fla/chunk_delta_h.py")
s = F.read_text()
if "_qfn_dummy_idx" in s:
    print("already")
    raise SystemExit

anchor = """    chunk_gated_delta_rule_fwd_kernel_h_blockdim64[grid](
        k=k,"""
assert s.count(anchor) == 1, s.count(anchor)

dummy = """    _qfn_dummy_idx = None
    if initial_state_indices is None:
        _qfn_dummy_idx = torch.zeros(N, dtype=torch.int32, device=k.device)
        initial_state_indices = _qfn_dummy_idx

"""
s = s.replace(anchor, dummy + anchor, 1)
shutil.copy(F, str(F) + ".bak_qfn_fla")
F.write_text(s)
ast.parse(s)
print("dummy indices patched")
