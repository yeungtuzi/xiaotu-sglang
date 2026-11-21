"""0.5.21：MUSA 上禁用 hc_mix 的 persistent 融合 kernel（60 CTA 软件栅栏每次 ~263 µs），
回退到五内核链。可用 SGLANG_MUSA_HC_MIX=1 强制启用。"""
import ast
import pathlib
import shutil

F = pathlib.Path("/home/mccuseradmin/s5000/sgl-0521/sglang/kernels/ops/gemm/hc_mix.py")
s = F.read_text()
if "_qfn_musa_gate" in s:
    print("already")
    raise SystemExit

anchor = "def fused_hc_mix_supported("
start = s.index(anchor)
sig_end = s.index(":\n", s.index(") -> bool", start)) + 2
gate = '''    # _qfn_musa_gate: MUSA 上 persistent 融合核的软件栅栏过贵（~263 µs/次），
    # 默认回退到五内核链；SGLANG_MUSA_HC_MIX=1 可强制启用。
    from sglang.srt.utils.common import is_musa

    if is_musa():
        import os as _os

        if _os.environ.get("SGLANG_MUSA_HC_MIX", "0") != "1":
            return False
'''
s = s[:sig_end] + gate + s[sig_end:]
shutil.copy(F, str(F) + ".bak_qfn_hcmix")
F.write_text(s)
ast.parse(s)
print("hc_mix gate installed")
