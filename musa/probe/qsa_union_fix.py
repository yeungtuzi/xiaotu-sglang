"""用 cat+unique 逐 tile 构建并集（慢但正确），验证 kernel 数值。"""
import ast

p = "/home/mccuseradmin/s5000/probe/qsa_tiled_proto.py"
s = open(p).read()
old_start = s.index("    # 每 tile 的块并集")
old_end = s.index("    return union, mask, U_max")
new = '''    # 每 tile 并集：逐 tile cat+unique（正确性优先）
    rows_all = idx
    lens_l = []
    tiles_tok = []
    for t in range(n_tiles):
        rows = torch.arange(TILE_R, device=dev) + t * TILE_R
        rows = rows[rows < n_rows]
        sub = rows_all[rows].reshape(-1)
        sub = sub[sub >= 0]
        u = torch.unique(sub // BS) * BS          # 统一到块起点
        tk = (u[:, None] + torch.arange(BS, device=dev)[None, :]).reshape(-1)
        tk = torch.sort(tk).values
        tiles_tok.append(tk)
        lens_l.append(tk.numel())
    U_max = max(lens_l)
    union = torch.zeros(n_tiles, U_max + 1, dtype=torch.int32, device=dev)
    mask = torch.zeros(n_tiles, TILE_R, U_max, dtype=torch.int8, device=dev)
    for t, tk in enumerate(tiles_tok):
        union[t, 0] = tk.numel()
        union[t, 1:1 + tk.numel()] = tk
        rows = torch.arange(TILE_R, device=dev) + t * TILE_R
        rows = rows[rows < n_rows]
        sub = rows_all[rows]                       # [Tr, topk] token id
        pos = torch.searchsorted(tk.unsqueeze(0).expand(sub.shape[0], -1), sub.clamp(min=0))
        pos = pos.clamp(max=tk.numel() - 1)
        hit = (sub >= 0) & (tk[pos] == sub)
        rr = torch.arange(rows.numel(), device=dev)[:, None].expand_as(pos)
        mask[t, rr[hit], pos[hit]] = 1
    print(f"  union 块数: mean={sum(lens_l)/len(lens_l)/BS:.0f} max={U_max/BS:.0f}")
'''
s = s[:old_start] + new + s[old_end:]
open(p, "w").write(s)
ast.parse(s)
print("union builder replaced")
