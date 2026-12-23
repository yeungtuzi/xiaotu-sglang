"""fork: MUSA 上禁用 hc_mix 融合核（用回退链），验证它是否是图 replay 越界源。"""
import ast
import pathlib
import shutil

F = pathlib.Path("/home/mccuseradmin/s5000/sglang-qsa/python/sglang/kernels/ops/gemm/hc_mix.py")
s = F.read_text()
if "_qfn_fork_hc_off" in s:
    print("already")
    raise SystemExit
anchor = "def fused_hc_mix_supported("
start = s.index(anchor)
sig_end = s.index(":\n", s.index(") -> bool", start)) + 2
gate = '''    # _qfn_fork_hc_off
    from sglang.srt.utils.device import is_musa

    if is_musa():
        return False
'''
s = s[:sig_end] + gate + s[sig_end:]
shutil.copy(F, str(F) + ".bak_qfn_hcoff")
F.write_text(s)
ast.parse(s)
print("fork hc_mix disabled on musa")
