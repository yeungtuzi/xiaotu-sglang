"""0.5.21：MUSA 上把 CUDA-only 的 fast_topk 换成纯 torch 实现（全程 device 端）。"""
import ast
import pathlib
import shutil

F = pathlib.Path("/home/mccuseradmin/s5000/sgl-0521/sglang/kernels/ops/attention/fast_topk.py")
s = F.read_text()
if "_musa_fast_topk" in s:
    print("already")
    raise SystemExit

helper = '''def _musa_fast_topk(
    score: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    row_starts=None,
) -> torch.Tensor:
    """MUSA 回退：纯 torch 的 per-row top-k（全程 device 端，无 host 同步）。"""
    B, L = score.shape
    device = score.device
    if row_starts is None:
        starts = torch.zeros(B, dtype=torch.int32, device=device)
    else:
        starts = row_starts.to(torch.int32)
    ar = torch.arange(L, device=device).unsqueeze(0)
    lo = starts.unsqueeze(1)
    hi = (starts + lengths.to(torch.int32)).unsqueeze(1)
    valid = (ar >= lo) & (ar < hi)
    masked = score.masked_fill(~valid, float("-inf"))
    vals, idx = torch.topk(masked, topk, dim=-1)
    rel = idx.to(torch.int32) - lo
    out = torch.where(torch.isinf(vals) & (vals < 0), torch.full_like(rel, -1), rel)
    return out


'''

start = s.index("def fast_topk(")
sig_end = s.index(") -> torch.Tensor:", start) + len(") -> torch.Tensor:\n")
insert = """    from sglang.srt.utils.common import is_musa

    if is_musa():
        return _musa_fast_topk(score, lengths, topk, row_starts)
"""
s = s[:start] + helper + s[start:sig_end] + insert + s[sig_end:]

shutil.copy(F, str(F) + ".bak_qfn")
F.write_text(s)
ast.parse(s)
print("fast_topk patched")
