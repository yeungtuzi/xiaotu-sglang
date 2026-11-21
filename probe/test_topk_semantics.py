"""校验 _musa_fast_topk 与参考实现对拍。"""
import torch
import torchada  # noqa: F401

from sglang.kernels.ops.attention.fast_topk import _musa_fast_topk


def ref(score, lengths, topk, starts):
    B, L = score.shape
    out = torch.full((B, topk), -1, dtype=torch.int32)
    for b in range(B):
        s, n = int(starts[b]), int(lengths[b])
        if n <= 0:
            continue
        k = min(topk, n)
        v, i = torch.topk(score[b, s : s + n], k)
        out[b, :k] = (i + s - s).to(torch.int32)  # 相对 row_start
    return out


torch.manual_seed(0)
B, L, topk = 3, 700, 512
score = torch.randn(B, L, device="musa")
lengths = torch.tensor([700, 300, 40], dtype=torch.int32, device="musa")
starts = torch.tensor([0, 0, 0], dtype=torch.int32, device="musa")
got = _musa_fast_topk(score, lengths, topk, starts).cpu()
exp = ref(score.cpu(), lengths.cpu(), topk, starts.cpu())

ok = True
for b in range(B):
    n = int(lengths[b])
    k = min(topk, n)
    g = set(got[b, :k].tolist())
    e = set(exp[b, :k].tolist())
    if g != e:
        ok = False
        print(f"row{b} mismatch: n={n} got={len(g)} exp={len(e)} diff={len(g ^ e)}")
    if n < topk and not bool((got[b, k:] == -1).all()):
        ok = False
        print(f"row{b} padding not -1")
    if n == 0 and not bool((got[b] == -1).all()):
        ok = False
print("TOPK_SEMANTICS_OK" if ok else "TOPK_SEMANTICS_FAIL")
