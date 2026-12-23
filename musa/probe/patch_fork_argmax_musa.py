"""fork: MUSA 上强制 argmax 走 torch 回退（argmax_jit 在图里会 MUSA error）。"""
import ast
import pathlib
import shutil

F = pathlib.Path("/home/mccuseradmin/s5000/sglang-qsa/python/sglang/kernels/ops/sampling/__init__.py")
s = F.read_text()
if "_qfn_argmax_musa" in s:
    print("already")
    raise SystemExit

old = "    if logits.is_cuda and argmax_jit.can_argmax(logits):"
assert s.count(old) == 1, s.count(old)
new = """    # _qfn_argmax_musa: MUSA 上 argmax_jit 在图 replay 时报 MUSA error，强制 torch 回退。
    from sglang.srt.utils.common import is_musa

    if logits.is_cuda and not is_musa() and argmax_jit.can_argmax(logits):"""
s = s.replace(old, new, 1)
shutil.copy(F, str(F) + ".bak_qfn_argmax")
F.write_text(s)
ast.parse(s)
print("argmax musa fallback patched")
