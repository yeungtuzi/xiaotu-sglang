"""QSA 分块复用原型：一个 program 处理 TILE_R 行，union 内 K/V 只 gather 一次。

对照：(a) torch 参考实现（逐行 gather+softmax）；(b) 现有 sglang kernel 计时。
"""
import time

import torch
import triton
import triton.language as tl

BS = 4


@triton.jit
def _qsa_tiled(
    Q, K, V, UNION, MASK, OUT,
    TILE_R: tl.constexpr, NPAD: tl.constexpr,
    G: tl.constexpr, GP2: tl.constexpr, R: tl.constexpr, D: tl.constexpr, BN: tl.constexpr,
    sq_m, sq_g, sq_d, sk_n, sk_d, sv_n, sv_d, su_t, su_u, sm_t, sm_r, sm_u,
    scale,
):
    pid_t = tl.program_id(0)
    r0 = pid_t * TILE_R
    offs_r = tl.arange(0, R)                      # (row, group) 展平（group padding 到 GP2）
    row = offs_r // GP2
    grp = offs_r % GP2
    lane_ok = grp < G
    offs_d = tl.arange(0, D)
    q = tl.load(Q + (r0 + row)[:, None] * sq_m + grp[:, None] * sq_g + offs_d[None, :] * sq_d,
                mask=((r0 + row < NPAD) & lane_ok)[:, None], other=0.0)
    q = (q * scale * 1.4426950408889634).to(q.dtype)

    m_i = tl.full((R,), -1e38, tl.float32)   # 有限初值，避免 -inf - -inf = nan
    l_i = tl.zeros((R,), tl.float32)
    acc = tl.zeros((R, D), tl.float32)

    U = tl.load(UNION + pid_t * su_t + tl.arange(0, 1) * 0 + 0)   # 占位，实际用 mask 行长度
    n_union = tl.load(UNION + pid_t * su_t)                        # [0] = 长度
    for j0 in range(0, n_union, BN):
        j = j0 + tl.arange(0, BN)
        tok = tl.load(UNION + pid_t * su_t + 1 + j, mask=j < n_union, other=0)
        kk = tl.load(K + tok[None, :] * sk_n + offs_d[:, None] * sk_d, mask=j[None, :] < n_union, other=0.0)
        qk = tl.dot(q, kk)                                         # [R, BN]
        mrow = tl.load(MASK + pid_t * sm_t + (row[:, None] * sm_r) + j[None, :] * sm_u,
                       mask=j[None, :] < n_union, other=0)
        qk = tl.where(mrow != 0, qk, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        vv = tl.load(V + tok[:, None] * sv_n + offs_d[None, :] * sv_d, mask=(j < n_union)[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(vv.dtype), vv)
        m_i = m_new
    out = acc / l_i[:, None]
    tl.store(OUT + (r0 + row)[:, None] * sq_m + grp[:, None] * sq_g + offs_d[None, :],
             out.to(OUT.dtype.element_ty), mask=((r0 + row < NPAD) & lane_ok)[:, None])


def build_tile_data(idx, TILE_R, n_rows, D, dev):
    """idx: [rows, topk] (block 对齐 token 索引, -1 padding) -> union/mask。"""
    n_tiles = (n_rows + TILE_R - 1) // TILE_R
    # 全局块 id 压缩
    blk = torch.where(idx >= 0, idx // BS, torch.full_like(idx, -1))
    nb = int(blk.max()) + 1
    # 每 tile 的块并集（用 scatter 到 [tiles, nb] bool，分块做以省内存）
    un = torch.zeros(n_tiles, nb, dtype=torch.int16, device=dev)   # bool 的 accumulate 不 OR，用 int
    tile_of_row = torch.arange(n_rows, device=dev) // TILE_R
    flat_blk = blk.reshape(-1)
    flat_tile = tile_of_row.unsqueeze(1).expand_as(blk).reshape(-1)
    ok = flat_blk >= 0
    un.index_put_((flat_tile[ok], flat_blk[ok]), torch.ones(1, dtype=torch.int16, device=dev), accumulate=True)
    un = un > 0
    lens = un.sum(1)
    U_max = int(lens.max()) * BS + BS
    print(f"  tile 并集块数: mean={lens.float().mean():.0f} max={int(lens.max())} (每行块数≈{int((blk[0]>=0).sum())})")
    union = torch.zeros(n_tiles, U_max + 1, dtype=torch.int32, device=dev)
    mask = torch.zeros(n_tiles, TILE_R, U_max, dtype=torch.int8, device=dev)
    # 逐 tile 构建（n_tiles 不大）
    blklist = un.nonzero()
    order = torch.argsort(blklist[:, 0])
    blklist = blklist[order]
    counts = torch.bincount(blklist[:, 0], minlength=n_tiles)
    starts = torch.cumsum(counts, 0) - counts
    for t in range(n_tiles):
        s, c = int(starts[t]), int(counts[t])
        if c == 0:
            union[t, 0] = 0
            continue
        blocks = blklist[s:s + c, 1]
        toks = (blocks[:, None] * BS + torch.arange(BS, device=dev)[None, :]).reshape(-1)
        toks = torch.sort(toks).values
        union[t, 0] = toks.numel()
        union[t, 1:1 + toks.numel()] = toks
        # mask
        rows = torch.arange(TILE_R, device=dev) + t * TILE_R
        rows = rows[rows < n_rows]
        sub = idx[rows]                                  # [Tr, topk] 注意：用 token id，不是块 id
        pos = torch.searchsorted(toks, sub.clamp(min=0))
        pos = pos.clamp(max=toks.numel() - 1)
        hit = (sub >= 0) & (toks[pos] == sub)
        rr = torch.arange(rows.numel(), device=dev)[:, None].expand_as(pos)
        mask[t, rr[hit], pos[hit]] = 1
    return union, mask, U_max


dev = "musa"
torch.manual_seed(0)
ROWS, TOPK, G, D = 2048, 2048, 12, 256
NB = 1024
win = 480
idx = torch.full((ROWS, TOPK), -1, dtype=torch.int32, device=dev)
base = (torch.arange(ROWS, device=dev) // 2).clamp(0, NB - win - 1)
for r in range(0, ROWS, 256):
    rr = torch.arange(r, min(r + 256, ROWS), device=dev)
    b0 = base[rr].unsqueeze(1) + torch.arange(win, device=dev).unsqueeze(0)     # 窗口（互不重复）
    # 窗口外的块里随机取，保证整行块唯一（真实 indices 也是唯一的）
    perm = torch.argsort(torch.rand(rr.numel(), NB, device=dev), dim=1)
    blocks = torch.zeros(rr.numel(), 512, dtype=torch.long, device=dev)
    for i in range(rr.numel()):
        w = b0[i].tolist()
        wset = set(w)
        cand = [b for b in perm[i].tolist() if b not in wset][: 512 - win]
        blocks[i] = torch.tensor(w + cand, device=dev)
    toks = (blocks[:, :, None] * BS + torch.arange(BS, device=dev)[None, None, :]).reshape(rr.numel(), -1)
    idx[r:r + rr.numel(), :toks.shape[1]] = toks[:, :TOPK]

q = (torch.randn(ROWS, G, D, device=dev) * 0.1).to(torch.bfloat16)
k = (torch.randn(NB * BS, 1, D, device=dev) * 0.1).to(torch.bfloat16)
v = (torch.randn(NB * BS, 1, D, device=dev) * 0.1).to(torch.bfloat16)
scale = 1.0 / (D ** 0.5)

# 参考实现（逐行）
def ref():
    out = torch.zeros(ROWS, G, D, device=dev, dtype=torch.float32)
    for r in range(0, ROWS, 128):
        rows = torch.arange(r, min(r + 128, ROWS), device=dev)
        t = idx[rows]                                            # [b, T]
        ok = t >= 0
        kk = k[:, 0, :][t.clamp(min=0)]                          # [b, T, D]
        vv = v[:, 0, :][t.clamp(min=0)]
        qq = q[rows].float()                                     # [b, G, D]
        s = torch.einsum("bgd,btd->bgt", qq, kk.float()) * scale
        s = s.masked_fill(~ok[:, None, :], -float("inf"))
        p = torch.softmax(s, -1)
        out[rows] = torch.einsum("bgt,btd->bgd", p, vv.float())
    return out

t0 = time.perf_counter()
r_ref = ref().to(torch.bfloat16)
torch.musa.synchronize()
print(f"参考实现: {(time.perf_counter()-t0)*1e3:.1f} ms", flush=True)

for TILE_R in (2, 4, 8):
    union, mask, U_max = build_tile_data(idx, TILE_R, ROWS, D, dev)
    n_tiles = (ROWS + TILE_R - 1) // TILE_R
    out = torch.zeros(ROWS, G, D, device=dev, dtype=torch.bfloat16)
    for BN in (64,):
        try:
            _qsa_tiled[(n_tiles,)](
                q, k, v, union, mask, out,
                TILE_R, ROWS, G, 16, TILE_R * 16, D, BN,
                q.stride(0), q.stride(1), q.stride(2),
                k.stride(0), k.stride(2), v.stride(0), v.stride(2),
                union.stride(0), union.stride(1), mask.stride(0), mask.stride(1), mask.stride(2),
                scale, num_warps=8,
            )
            torch.musa.synchronize()
        except Exception as ex:
            print(f"  TILE_R={TILE_R} BN={BN}: FAIL {type(ex).__name__}: {str(ex)[:110]}", flush=True)
            continue
        rel = float((out.float() - r_ref.float()).abs().max() / r_ref.float().abs().max())
        for _ in range(1):
            _qsa_tiled[(n_tiles,)](q, k, v, union, mask, out, TILE_R, ROWS, G, 16, TILE_R * 16, D, BN,
                                   q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(2),
                                   v.stride(0), v.stride(2), union.stride(0), union.stride(1),
                                   mask.stride(0), mask.stride(1), mask.stride(2), scale, num_warps=8)
        torch.musa.synchronize()
        t0 = time.perf_counter()
        for _ in range(3):
            _qsa_tiled[(n_tiles,)](q, k, v, union, mask, out, TILE_R, ROWS, G, 16, TILE_R * 16, D, BN,
                                   q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(2),
                                   v.stride(0), v.stride(2), union.stride(0), union.stride(1),
                                   mask.stride(0), mask.stride(1), mask.stride(2), scale, num_warps=8)
        torch.musa.synchronize()
        ms = (time.perf_counter() - t0) / 3 * 1e3
        print(f"  TILE_R={TILE_R} BN={BN}: {ms:8.2f} ms  rel={rel:.2e}", flush=True)
        if TILE_R == 2:
            g = out.float(); rr2 = r_ref.float()
            for row in (200, 201, 1000):
                print(f"    row{row}: |got|={g[row].norm():.4f} |ref|={rr2[row].norm():.4f} "
                      f"cos={(g[row].flatten()*rr2[row].flatten()).sum()/(g[row].norm()*rr2[row].norm()+1e-9):.4f}")
            t = 100 // TILE_R
            print(f"    mask[t={t}] 每行选中 token 数: {mask[t].sum(1).tolist()[:4]} "
                  f"union={int(union[t,0])}")
            print(f"    idx 每行有效: {[(idx[r]>=0).sum().item() for r in (200,201)]}")
