"""QSA 分块复用 kernel（生产形态）：矢量并集/mask + 块粒度 mask。

- indices: [rows, topk] int32, -1 padding, 4-token 块对齐
- 输出与逐行参考实现逐元素对齐
"""
import time

import torch
import triton
import triton.language as tl

BLK = 4          # QSA compress_ratio
NB_BLK = 16      # 每次迭代处理的 union 块数（= 64 token）
GP2 = 16         # GQA group padding


@triton.jit
def _qsa_tiled(
    Q, K, V, UB, MB, OUT,
    TILE_R: tl.constexpr, R: tl.constexpr, NPAD: tl.constexpr,
    G: tl.constexpr, D: tl.constexpr, NBB: tl.constexpr, BN: tl.constexpr,
    NUB: tl.constexpr,
    sq_m, sq_g, sq_d, sk_n, sk_d, sv_n, sv_d,
    su_t, su_u, sm_t, sm_r, sm_u,
    scale,
):
    pid = tl.program_id(0)
    r0 = pid * TILE_R
    offs_r = tl.arange(0, R)
    row = offs_r // GP2
    grp = offs_r % GP2
    lane_ok = grp < G
    offs_d = tl.arange(0, D)
    q = tl.load(Q + (r0 + row)[:, None] * sq_m + grp[:, None] * sq_g + offs_d[None, :] * sq_d,
                mask=((r0 + row < NPAD) & lane_ok)[:, None], other=0.0)
    q = (q * scale * 1.4426950408889634).to(q.dtype)

    m_i = tl.full((R,), -1e38, tl.float32)
    l_i = tl.zeros((R,), tl.float32)
    acc = tl.zeros((R, D), tl.float32)

    n_ub = tl.minimum(tl.load(UB + pid * su_t), NUB)      # union 块数（用 constexpr 上界保证可终止）
    jj = tl.arange(0, BLK)
    for b0 in range(0, NUB, NBB):
        bidx = b0 + tl.arange(0, NBB)
        blk = tl.load(UB + pid * su_t + 1 + bidx, mask=bidx < n_ub, other=0)
        tok = (blk[:, None] * BLK + jj[None, :]).reshape(BN)        # [BN] token ids
        kmask = (bidx < n_ub)[:, None].broadcast_to(NBB, BLK).reshape(BN)
        kc = tl.load(K + tok[None, :] * sk_n + offs_d[:, None] * sk_d,
                     mask=kmask[None, :], other=0.0)                 # [D, BN]
        qk = tl.dot(q, kc)                                           # [R, BN]
        mb = tl.load(MB + pid * sm_t + row[:, None] * sm_r + bidx[None, :] * sm_u,
                     mask=bidx[None, :] < n_ub, other=0)             # [R, NBB]
        mrow = tl.reshape(tl.broadcast_to(mb[:, :, None], (R, NBB, BLK)), (R, BN))
        qk = tl.where(mrow != 0, qk, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        vc = tl.load(V + tok[:, None] * sv_n + offs_d[None, :] * sv_d,
                     mask=kmask[:, None], other=0.0)                 # [BN, D]
        acc = acc * alpha[:, None] + tl.dot(p.to(vc.dtype), vc)
        m_i = m_new

    out = acc / l_i[:, None]
    tl.store(OUT + (r0 + row)[:, None] * sq_m + grp[:, None] * sq_g + offs_d[None, :],
             out.to(OUT.dtype.element_ty), mask=((r0 + row < NPAD) & lane_ok)[:, None])


def build_union_mask(indices, TILE_R):
    """矢量构建 union（块粒度）与 mask（块粒度）。"""
    dev = indices.device
    rows, topk = indices.shape
    n_tiles = (rows + TILE_R - 1) // TILE_R
    blk = torch.where(indices >= 0, indices // BLK, torch.full_like(indices, -1))
    nb = int(blk.max()) + 1
    tile_of_row = torch.arange(rows, device=dev) // TILE_R

    # sel[t, b]：该 tile 是否选了块 b（重复写 1 无妨，不需要 accumulate）
    sel = torch.zeros(n_tiles, nb, dtype=torch.int8, device=dev)
    ft = tile_of_row.unsqueeze(1).expand_as(blk).reshape(-1)
    fb = blk.reshape(-1)
    ok = fb >= 0
    sel[ft[ok], fb[ok]] = 1
    U_b = int(sel.sum(1).max())
    # 每 tile 的 union 块列表（按块 id 升序）+ 该块在 tile 内的 rank
    rank = torch.cumsum(sel, 1) - 1                       # [n_tiles, nb]
    ub = torch.zeros(n_tiles, U_b + 1, dtype=torch.int32, device=dev)
    ub[:, 0] = sel.sum(1)
    nz = sel.nonzero()                                     # [K, 2] (tile, blk) 已按 tile,blk 升序
    ub[nz[:, 0], 1 + rank[nz[:, 0], nz[:, 1]]] = nz[:, 1]
    # mask[t, r, rank] = 1
    mb = torch.zeros(n_tiles, TILE_R, U_b, dtype=torch.int8, device=dev)
    rid = torch.arange(rows, device=dev) % TILE_R
    rk = rank[tile_of_row[ok], fb[ok]]                     # 每个 (row, blk) 的 rank
    mb[tile_of_row[ok], rid[ok], rk] = 1
    return ub, mb, U_b


dev = "musa"
torch.manual_seed(0)
ROWS, TOPK, G, D = 1024, 2048, 12, 256
NB = 1024
win = 480
idx = torch.full((ROWS, TOPK), -1, dtype=torch.int32, device=dev)
base = (torch.arange(ROWS, device=dev) // 2).clamp(0, NB - win - 1)
# 矢量化生成：窗口块 + 窗口右侧随机块（保证每行块唯一）
b_all = base.unsqueeze(1) + torch.arange(win, device=dev).unsqueeze(0)          # [ROWS, win]
room = (NB - (base + win)).clamp(min=1)
extra = (base + win).unsqueeze(1) + (torch.rand(ROWS, 512 - win, device=dev) * room.unsqueeze(1)).long()
blocks = torch.cat([b_all, extra.clamp(max=NB - 1)], 1)[:, :512]
toks = (blocks[:, :, None] * BLK + torch.arange(BLK, device=dev)[None, None, :]).reshape(ROWS, -1)
idx[:, :toks.shape[1]] = toks[:, :TOPK]
print(f"data ready: rows={ROWS} blocks/row={blocks.shape[1]}", flush=True)

q = (torch.randn(ROWS, G, D, device=dev) * 0.1).to(torch.bfloat16)
k = (torch.randn(NB * BLK, 1, D, device=dev) * 0.1).to(torch.bfloat16)
v = (torch.randn(NB * BLK, 1, D, device=dev) * 0.1).to(torch.bfloat16)
scale = 1.0 / (D ** 0.5)


def ref():
    out = torch.zeros(ROWS, G, D, device=dev, dtype=torch.float32)
    for r in range(0, ROWS, 128):
        rows = torch.arange(r, min(r + 128, ROWS), device=dev)
        t = idx[rows]
        okm = t >= 0
        kk = k[:, 0, :][t.clamp(min=0)]
        vv = v[:, 0, :][t.clamp(min=0)]
        s = torch.einsum("bgd,btd->bgt", q[rows].float(), kk.float()) * scale
        s = s.masked_fill(~okm[:, None, :], -float("inf"))
        p = torch.softmax(s, -1)
        out[rows] = torch.einsum("bgt,btd->bgd", p, vv.float())
    return out


print("ref computing...", flush=True)
r_ref = ref().to(torch.bfloat16)
print("ref done", flush=True)
for TILE_R in (2, 4):
    t0 = time.perf_counter()
    ub, mb, U_b = build_union_mask(idx, TILE_R)
    torch.musa.synchronize()
    build_ms = (time.perf_counter() - t0) * 1e3
    n_tiles = (ROWS + TILE_R - 1) // TILE_R
    print(f"  union 块数: mean={ub[:,0].float().mean():.0f} max={U_b}", flush=True)
    out = torch.zeros(ROWS, G, D, device=dev, dtype=torch.bfloat16)
    args = (q, k, v, ub, mb, out, TILE_R, TILE_R * GP2, ROWS, G, D, NB_BLK, NB_BLK * BLK, U_b,
            q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(2),
            v.stride(0), v.stride(2), ub.stride(0), ub.stride(1),
            mb.stride(0), mb.stride(1), mb.stride(2), scale)
    try:
        _qsa_tiled[(n_tiles,)](*args, num_warps=8)
        torch.musa.synchronize()
    except Exception as ex:
        print(f"TILE_R={TILE_R}: FAIL {type(ex).__name__}: {str(ex)[:300]}", flush=True)
        continue
    rel = float((out.float() - r_ref.float()).abs().max() / r_ref.float().abs().max())
    cos = float((out.float().flatten() * r_ref.float().flatten()).sum()
                / (out.float().norm() * r_ref.float().norm()))
    _qsa_tiled[(n_tiles,)](*args, num_warps=8)
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(3):
        _qsa_tiled[(n_tiles,)](*args, num_warps=8)
    torch.musa.synchronize()
    ms = (time.perf_counter() - t0) / 3 * 1e3
    print(f"TILE_R={TILE_R}: U_b={U_b} build={build_ms:6.2f} ms kernel={ms:6.2f} ms "
          f"rel={rel:.2e} cos={cos:.5f}", flush=True)
