"""0.5.21：MUSA 上用 Triton embedding kernel 替代 F.embedding（后者捕获期不支持）。

生成 sglang/srt/layers/musa_embedding.py，并把 UnquantizedEmbeddingMethod.embedding
在 is_musa() 时指向它。
"""
import ast
import pathlib

ROOT = pathlib.Path("/home/mccuseradmin/s5000/sgl-0521/sglang/srt/layers")

KERNEL = '''"""MUSA 安全的 embedding：Triton 实现，输出预分配，捕获期可用。"""
import torch
import triton
import triton.language as tl


@triton.jit
def _embedding_kernel(
    ids_ptr,
    w_ptr,
    out_ptr,
    n_rows,
    hidden,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= n_rows:
        return
    idx = tl.load(ids_ptr + row)
    offs = tl.arange(0, BLOCK)
    w_row = w_ptr + idx.to(tl.int64) * hidden
    o_row = out_ptr + row.to(tl.int64) * hidden
    for start in tl.static_range(0, hidden, BLOCK):
        cur = start + offs
        mask = cur < hidden
        val = tl.load(w_row + cur, mask=mask, other=0.0)
        tl.store(o_row + cur, val, mask=mask)


def musa_embedding(ids: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    ids = ids.contiguous()
    flat = ids.reshape(-1)
    out = torch.empty(
        (flat.shape[0], weight.shape[1]), dtype=weight.dtype, device=weight.device
    )
    BLOCK = 1024
    _embedding_kernel[(flat.shape[0],)](
        flat, weight, out, flat.shape[0], weight.shape[1], BLOCK=BLOCK
    )
    return out.view(*ids.shape, weight.shape[1])
'''

(ROOT / "musa_embedding.py").write_text(KERNEL)
ast.parse(KERNEL)

F = ROOT / "quantization" / "unquant.py"
s = F.read_text()
if "musa_embedding" in s:
    print("unquant already patched")
else:
    old = """    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        return F.embedding(input_, layer.weight)
"""
    assert s.count(old) == 1, s.count(old)
    new = """    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        from sglang.srt.utils.common import is_musa

        if is_musa():
            # MUSA: F.embedding(index_select) 在图捕获期不可用，改用 Triton kernel。
            from sglang.srt.layers.musa_embedding import musa_embedding

            return musa_embedding(input_, layer.weight)
        return F.embedding(input_, layer.weight)
"""
    F.write_text(s.replace(old, new, 1))
    ast.parse(F.read_text())
    print("unquant patched")
