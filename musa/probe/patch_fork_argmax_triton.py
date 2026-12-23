"""fork: MUSA 上 argmax 用 Triton kernel（MUDNN reduce-indices 在图 replay 中失败）。"""
import ast
import pathlib
import shutil

BASE = pathlib.Path("/home/mccuseradmin/s5000/sglang-qsa/python/sglang")
KER = BASE / "kernels/ops/sampling/argmax_triton_musa.py"
SAMPLING = BASE / "kernels/ops/sampling/__init__.py"

KER_CODE = '''"""MUSA 图安全的 per-row argmax（Triton 实现，避免 MUDNN reduce-indices）。"""
import torch
import triton
import triton.language as tl


@triton.jit
def _row_argmax_kernel(x_ptr, out_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = row.to(tl.int64) * n_cols
    best_val = -float("inf")
    best_idx = 0
    n_blocks = tl.cdiv(n_cols, BLOCK)
    for b in range(n_blocks):
        offs = b * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_cols
        v = tl.load(x_ptr + base + offs, mask=mask, other=-float("inf"))
        m = tl.max(v, axis=0)
        sel = tl.where(v == m, offs, n_cols)
        i = tl.min(sel, axis=0)
        take = m > best_val
        best_val = tl.where(take, m, best_val)
        best_idx = tl.where(take, i, best_idx)
    tl.store(out_ptr + row, best_idx.to(tl.int64))


def row_argmax(logits: torch.Tensor) -> torch.Tensor:
    """logits [n_rows, n_cols] -> int64 indices [n_rows]."""
    n_rows, n_cols = logits.shape
    out = torch.empty((n_rows,), dtype=torch.int64, device=logits.device)
    BLOCK = 1024
    _row_argmax_kernel[(n_rows,)](logits, out, n_cols, BLOCK=BLOCK)
    return out
'''
KER.write_text(KER_CODE)
ast.parse(KER_CODE)

s = SAMPLING.read_text()
old = "    if logits.is_cuda and not is_musa() and argmax_jit.can_argmax(logits):"
if "_qfn_argmax_triton" in s:
    print("already")
else:
    assert s.count(old) == 1, s.count(old)
    new = """    if is_musa():  # _qfn_argmax_triton
        from sglang.kernels.ops.sampling.argmax_triton_musa import row_argmax

        return row_argmax(logits.contiguous())
""" + old
    s = s.replace(old, new, 1)
    shutil.copy(SAMPLING, str(SAMPLING) + ".bak_qfn_argmax2")
    SAMPLING.write_text(s)
    ast.parse(s)
    print("argmax triton patch applied")
