"""检查 QSA indices 是否违反因果性（出现 row 之后的 token）。"""
import torch

for tag in ("ok40", "bad88"):
    d = torch.load(f"/home/mccuseradmin/s5000/probe/dump_{tag}.pt", map_location="cpu", weights_only=False)
    idx = d["idx"]
    rows, topk = idx.shape
    print(f"\n=== {tag}: rows={rows} topk={topk} ===")
    fut = 0
    tot = 0
    per_row = []
    for i in range(rows):
        v = idx[i][idx[i] >= 0]
        if v.numel() == 0:
            per_row.append((i, 0, -1, 0))
            continue
        f = int((v > i).sum())
        fut += f
        tot += int(v.numel())
        per_row.append((i, int(v.numel()), int(v.max()), f))
    print(f"有效项={tot} 未来项={fut} ({100 * fut / max(tot,1):.1f}%)")
    print("行: (有效数, 最大索引, 未来数)  前 8 行:",
          [(a, b, c) for _, a, b, c in per_row[:8]])
    print("  末 4 行:", [(n, m, f) for _, n, m, f in per_row[-4:]])
    # 是否稠密（0..i 全选）
    dense = sum(1 for i, n, m, _ in per_row if n == i + 1)
    print(f"稠密行(选中数==i+1)={dense}/{rows}")
