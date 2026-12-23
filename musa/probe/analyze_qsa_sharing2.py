"""确认每行唯一 token / 重复度 / 块分布。"""
import torch

d = torch.load("/home/mccuseradmin/s5000/probe/qsa_dump.pt", map_location="cpu", weights_only=False)
idx = d["idx"]
rows = idx.shape[0]
print("样例行 idx[:3, :12] =", idx[0, :12].tolist(), "|", idx[100, :12].tolist())
print("全局 idx 范围:", int(idx.min()), int(idx.max()))

for r in (0, 8, 100, 1000, 8000, 15000):
    row = idx[r]
    v = row[row >= 0]
    u = torch.unique(v)
    print(f"行 {r:5d}: 有效={v.numel():5d} 唯一 token={u.numel():5d} "
          f"块(4)={torch.unique(u // 4).numel():5d} 最小={int(u.min()):5d} 最大={int(u.max()):5d}")

# 相邻行 Jaccard（块集合）
def blocks(r):
    v = idx[r]
    v = v[v >= 0]
    return set((v // 4).tolist())

for a in (0, 1000, 8000):
    b1, b2 = blocks(a), blocks(a + 1)
    j = len(b1 & b2) / max(len(b1 | b2), 1)
    print(f"行 {a} 与 {a+1} 块集合: |A|={len(b1)} |B|={len(b2)} 交集={len(b1&b2)} Jaccard={j:.3f}")
