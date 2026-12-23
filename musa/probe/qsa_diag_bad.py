"""定位：多少行存在"部分块"（选中 token 数不是 4 的倍数）。"""
import torch

d = torch.load("/home/mccuseradmin/s5000/probe/qsa_dump.pt", map_location="cpu", weights_only=False)
idx = d["idx"]
rows = idx.shape[0]
valid = (idx >= 0).sum(1)
print(f"rows={rows} valid: mean={valid.float().mean():.0f} min={int(valid.min())} max={int(valid.max())}")
nonmul = (valid % 4) != 0
print(f"valid 不是 4 倍数的行数 = {int(nonmul.sum())}  (这些行必有部分块)")
print("前 40 行 valid:", valid[:40].tolist())
print("前 40 行是否有部分块:", [(int(v) % 4 != 0) for v in valid[:40]])
# 检查 token 是否严格块对齐：边界 4k..4k+3 连续
def check(r):
    v = idx[r][idx[r] >= 0]
    b = v // 4
    uniq, cnt = torch.unique(b, return_counts=True)
    return int(uniq.numel()), int((cnt == 4).sum())
for r in (0, 1, 31, 32, 33, 100, 8000, 15000):
    nb, nf = check(r)
    print(f"  行{r}: blocks={nb} full={nf} partial={nb-nf}")
