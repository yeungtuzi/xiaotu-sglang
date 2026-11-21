"""修正 _musa_fast_topk：k 不能超过行长度，超出部分补 -1。"""
import ast
import pathlib
import shutil

F = pathlib.Path("/home/mccuseradmin/s5000/sgl-0521/sglang/kernels/ops/attention/fast_topk.py")
s = F.read_text()
old_start = s.index("def _musa_fast_topk(")
old_end = s.index("def fast_topk(", old_start)
new = '''def _musa_fast_topk(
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
    k = min(int(topk), int(L))
    vals, idx = torch.topk(masked, k, dim=-1)
    rel = idx.to(torch.int32) - lo
    rel = torch.where(torch.isinf(vals) & (vals < 0), torch.full_like(rel, -1), rel)
    if k < int(topk):
        pad = torch.full(
            (B, int(topk) - k), -1, dtype=torch.int32, device=device
        )
        rel = torch.cat([rel, pad], dim=-1)
    return rel


'''
s = s[:old_start] + new + s[old_end:]
shutil.copy(F, str(F) + ".bak_qfn_topk2")
F.write_text(s)
ast.parse(s)
print("fast_topk k-clamp patched")
