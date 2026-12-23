"""QSA 分块复用 prefill kernel（QFNMX 反向移植新增，默认不启用）。

由 QFNMX_QSA_TILE=1 开启；TILE_R 由 QFNMX_QSA_TILE_R 控制（默认 2）。
"""
import torch
import triton
import triton.language as tl

BLK = 4          # QSA compress_ratio


@triton.jit
def _qsa_tiled(
    Q, K, V, UNION, MASK, OUT,
    TILE_R: tl.constexpr, NPAD: tl.constexpr,
    G: tl.constexpr, GP2: tl.constexpr, R: tl.constexpr, D: tl.constexpr, BN: tl.constexpr,
    sq_m, sq_g, sq_d, sk_n, sk_d, sv_n, sv_d, su_t, su_u, sm_t, sm_r, sm_u,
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

    n_union = tl.load(UNION + pid * su_t)
    for j0 in range(0, n_union, BN):
        j = j0 + tl.arange(0, BN)
        tok = tl.load(UNION + pid * su_t + 1 + j, mask=j < n_union, other=0)
        kk = tl.load(K + tok[None, :] * sk_n + offs_d[:, None] * sk_d,
                     mask=(j < n_union)[None, :], other=0.0)
        qk = tl.dot(q, kk)
        mrow = tl.load(MASK + pid * sm_t + row[:, None] * sm_r + j[None, :] * sm_u,
                       mask=j[None, :] < n_union, other=0)
        qk = tl.where(mrow != 0, qk, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        vv = tl.load(V + tok[:, None] * sv_n + offs_d[None, :] * sv_d,
                     mask=(j < n_union)[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(vv.dtype), vv)
        m_i = m_new

    out = acc / l_i[:, None]
    tl.store(OUT + (r0 + row)[:, None] * sq_m + grp[:, None] * sq_g + offs_d[None, :],
             out.to(OUT.dtype.element_ty), mask=((r0 + row < NPAD) & lane_ok)[:, None])


@torch.no_grad()
def build_union_mask(indices, TILE_R):
    """块级并集（超集）+ token 级精确 mask，全矢量、int32。"""
    dev = indices.device
    rows, topk = indices.shape
    n_tiles = (rows + TILE_R - 1) // TILE_R
    nb = int(indices.max()) // BLK + 2

    flat = indices.reshape(-1)
    keep = flat >= 0
    ar = torch.arange(rows * topk, device=dev, dtype=torch.int32)
    row_of_all = ar // topk
    sel_tok = flat[keep]
    row_of = row_of_all[keep]
    rid_of = row_of % TILE_R
    tile_of = row_of // TILE_R
    blk_of = sel_tok // BLK

    # 块级 selected 矩阵 → union 与 rank
    sel = torch.zeros(n_tiles, nb, dtype=torch.int8, device=dev)
    sel[tile_of.long(), blk_of.long()] = 1
    U_b = int(sel.sum(1).max())
    Utok = U_b * BLK
    rank = torch.cumsum(sel, 1, dtype=torch.int32) - 1

    union = torch.zeros(n_tiles, Utok + 1, dtype=torch.int32, device=dev)
    union[:, 0] = (sel.sum(1) * BLK).to(torch.int32)
    nz = sel.nonzero()
    rk = rank[nz[:, 0], nz[:, 1]]
    for j in range(BLK):
        union[nz[:, 0], 1 + rk * BLK + j] = (nz[:, 1] * BLK + j).to(torch.int32)

    # token 级 mask：pos = rank[tile, blk]*BLK + tok%BLK
    mask = torch.zeros(n_tiles, TILE_R, Utok, dtype=torch.int8, device=dev)
    pos = rank[tile_of.long(), blk_of.long()] * BLK + (sel_tok % BLK)
    mask[tile_of.long(), rid_of.long(), pos.long()] = 1
    return union, mask, Utok


@torch.no_grad()
def qfnmx_qsa_prefill_tiled(q, k, v, indices, scale, tile_r=2, num_warps=8):
    """入口：q [rows, G, D]，k/v [ntok, 1, D]，indices [rows, topk] int32。"""
    rows, G, D = q.shape
    if indices.dim() == 3:
        indices = indices.reshape(rows, -1)
    indices = indices.to(torch.int32).contiguous()
    union, mask, Utok = build_union_mask(indices, tile_r)
    out = torch.zeros(rows, G, D, device=q.device, dtype=q.dtype)
    n_tiles = (rows + tile_r - 1) // tile_r
    _qsa_tiled[(n_tiles,)](
        q, k, v, union, mask, out,
        tile_r, rows, G, 16, tile_r * 16, D, 64,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(2), v.stride(0), v.stride(2),
        union.stride(0), union.stride(1), mask.stride(0), mask.stride(1), mask.stride(2),
        scale, num_warps=num_warps,
    )
    return out
