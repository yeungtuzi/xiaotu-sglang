"""QFNMX_QSA_TORCH_TOPK=1 时 QSA top-k 走 torch 参考路径（排查 Triton fast_topk）。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/qsa/kernel.py"
s = open(p).read()
if "QFNMX_TOPK_TORCH" in s:
    print("already")
    raise SystemExit(0)
old = """    lengths = (row_ends - row_starts).to(device=logits.device, dtype=torch.int32)
    starts = row_starts.to(device=logits.device, dtype=torch.int32)
    if logits.is_cuda:"""
new = """    lengths = (row_ends - row_starts).to(device=logits.device, dtype=torch.int32)
    starts = row_starts.to(device=logits.device, dtype=torch.int32)
    # QFNMX_TOPK_TORCH: 排查用，强制 torch 参考实现
    import os as _os

    _force_torch = _os.environ.get("QFNMX_QSA_TORCH_TOPK", "0") == "1"
    if logits.is_cuda and not _force_torch:"""
assert old in s, "anchor"
s = s.replace(old, new, 1)
open(p, "w").write(s)
ast.parse(s)
print("torch topk switch added")
