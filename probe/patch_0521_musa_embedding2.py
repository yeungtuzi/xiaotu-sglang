"""修正 Triton embedding kernel：NBLK 作为 constexpr。"""
import ast
import pathlib

F = pathlib.Path("/home/mccuseradmin/s5000/sgl-0521/sglang/srt/layers/musa_embedding.py")
KERNEL = '''"""MUSA 安全的 embedding：Triton 实现，输出预分配，捕获期可用。"""
import torch
import triton
import triton.language as tl


@triton.jit
def _embedding_kernel(
    ids_ptr,
    w_ptr,
    out_ptr,
    hidden,
    BLOCK: tl.constexpr,
    NBLK: tl.constexpr,
):
    row = tl.program_id(0)
    idx = tl.load(ids_ptr + row)
    offs = tl.arange(0, BLOCK)
    w_row = w_ptr + idx.to(tl.int64) * hidden
    o_row = out_ptr + row.to(tl.int64) * hidden
    for b in tl.static_range(0, NBLK):
        cur = b * BLOCK + offs
        mask = cur < hidden
        val = tl.load(w_row + cur, mask=mask, other=0.0)
        tl.store(o_row + cur, val, mask=mask)


def musa_embedding(ids: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    ids = ids.contiguous()
    flat = ids.reshape(-1)
    hidden = weight.shape[1]
    out = torch.empty((flat.shape[0], hidden), dtype=weight.dtype, device=weight.device)
    BLOCK = 1024
    NBLK = (hidden + BLOCK - 1) // BLOCK
    _embedding_kernel[(flat.shape[0],)](
        flat, weight, out, hidden, BLOCK=BLOCK, NBLK=NBLK
    )
    return out.view(*ids.shape, hidden)
'''
F.write_text(KERNEL)
ast.parse(KERNEL)
print("kernel rewritten")
