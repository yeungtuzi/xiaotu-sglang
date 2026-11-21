"""验证 qsa_fast_topk 的「有效块在前、-1 在后」契约。"""
import sys

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
import torch  # noqa: E402

from sglang.srt.layers.attention.qsa.kernel import qsa_fast_topk  # noqa: E402

E = 512          # topk
M = 54           # 行数
NB = 14          # 实际压缩块数
torch.manual_seed(0)
logits = torch.randn(M, NB, device="musa", dtype=torch.float32)
starts = torch.zeros(M, dtype=torch.int32, device="musa")
ends = (torch.arange(M, device="musa") // 4).to(torch.int32)

out = qsa_fast_topk(logits, starts, ends, E)
print("输出 shape =", tuple(out.shape), " dtype =", out.dtype)
o = out.cpu()
print("行0 前 20 个:", o[0, :20].tolist())
print("行53 前 20 个:", o[53, :20].tolist())

# 契约检查：-1 之后不应再出现有效值
bad = 0
for r in range(M):
    row = o[r].tolist()
    seen_pad = False
    for v in row:
        if v < 0:
            seen_pad = True
        elif seen_pad:
            bad += 1
            if bad <= 3:
                print(f"  ✗ 行{r}: -1 之后又出现有效值 {v}")
            break
print(f"\n破坏「有效在前、-1 在后」契约的行数: {bad}/{M}")

neg = (o < 0).sum().item()
print(f"输出中 -1 的个数: {neg}  (期望 = M*(E-NB) = {M*(E-NB)})")
# 有效值是否都落在 [0, NB)
valid = o[o >= 0]
print(f"有效值范围: [{int(valid.min())}, {int(valid.max())}]  (期望 ⊂ [0,{NB-1}])")
