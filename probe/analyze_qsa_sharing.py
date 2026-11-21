"""统计 QSA 选中块的跨行共享率：决定「块并集 tile」能省多少流量。"""
import torch

d = torch.load("/home/mccuseradmin/s5000/probe/qsa_dump.pt", map_location="cpu", weights_only=False)
idx = d["idx"]            # [rows, topk] token indices
rows, topk = idx.shape
print(f"rows={rows} topk={topk} dtype={idx.dtype}")

valid = idx >= 0
per_row_tokens = valid.sum(1).float()
print(f"每行有效 token 数: mean={per_row_tokens.mean():.0f} min={per_row_tokens.min():.0f} max={per_row_tokens.max():.0f}")

for BS in (4, 8):
    blk = torch.where(valid, idx // BS, torch.full_like(idx, -1))
    per_row_blocks = torch.stack([torch.unique(r[r >= 0]) for r in blk[:512]]).shape
    # 每行唯一块数的均值（取前 512 行抽样）
    cnt = [int(torch.unique(r[r >= 0]).numel()) for r in blk[:512]]
    avg_blocks = sum(cnt) / len(cnt)
    print(f"\n块大小={BS}: 每行唯一块数 mean={avg_blocks:.0f} (token {per_row_tokens.mean():.0f})")

    for T in (16, 64, 128, 256):
        ratios = []
        for s in range(0, min(rows, 512) - T + 1, max(T, 64)):
            tile = blk[s:s + T]
            flat = tile[tile >= 0]
            union = torch.unique(flat).numel()
            total = sum(int(torch.unique(r[r >= 0]).numel()) for r in tile)
            ratios.append(total / max(union, 1))
        if ratios:
            r = sum(ratios) / len(ratios)
            print(f"  tile={T:4d} 行: 重复读取倍数 mean={r:.2f}x  ⇒ 块并集可省 {100*(1-1/r):.0f}% 流量")

# 全量统计（块大小 4）
BS = 4
blk = torch.where(valid, idx // BS, torch.full_like(idx, -1))
flat = blk[blk >= 0]
uniq_all = torch.unique(flat).numel()
total_all = sum(int(torch.unique(r[r >= 0]).numel()) for r in blk[:1024]) * (rows / 1024)
print(f"\n全量: 总选中块次≈{total_all:.0f}, 唯一块={uniq_all}, 放大≈{total_all/max(uniq_all,1):.0f}x")
