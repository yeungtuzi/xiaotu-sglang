"""分专家块处理，避免一次性分配 [E, m_pad, H] 巨大中间张量。"""
import torch
import triton
import triton.language as tl

LUT_CACHE = {}


@triton.jit
def _deq_kernel(p_ptr, s_ptr, o_ptr, K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    kb = tl.program_id(1)
    offs = kb * BLOCK + tl.arange(0, BLOCK)
    mask = offs < K
    packed = tl.load(p_ptr + row * (K // 2) + (offs // 2), mask=mask, other=0)
    nib = tl.where(offs % 2 == 0, packed & 0x0F, packed >> 4)
    sign = (nib >> 3) & 1
    expo = (nib >> 1) & 3
    mant = nib & 1
    mf = mant.to(tl.float32)
    base = tl.where(expo == 0, 0.0, tl.where(expo == 1, 1.0, tl.where(expo == 2, 2.0, 4.0)))
    mag = tl.where(expo == 0, mf * 0.5, base * (1.0 + mf * 0.5))
    val = tl.where(sign == 1, -mag, mag)
    sc = tl.load(s_ptr + row * (K // 32) + (offs // 32), mask=mask, other=127).to(tl.float32)
    tl.store(o_ptr + row * K + offs, (val * tl.exp2(sc - 127.0)).to(tl.bfloat16), mask=mask)


def dequant_packed(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    E, N, Kh = packed.shape
    K = Kh * 2
    out = torch.empty((E, N, K), dtype=torch.bfloat16, device=packed.device)
    rows = E * N
    BLOCK = 1024
    _deq_kernel[(rows, triton.cdiv(K, BLOCK))](
        packed.reshape(rows, Kh), scales.reshape(rows, K // 32),
        out.reshape(rows, K), K, BLOCK, num_warps=8)
    return out


def fast_moe(hidden_states, w13, s13, w2, s2, topk_weights, topk_ids, chunk=None):
    """按专家分块计算，块内用全局 slot id 建桶，避免越界。"""
    import os

    T, H = hidden_states.shape
    topk = topk_ids.shape[1]
    device = hidden_states.device
    chunk = chunk or int(os.environ.get("SGLANG_MXFP4_FASTMOE_CHUNK", "128"))
    out = torch.zeros_like(hidden_states)
    used = torch.unique(topk_ids.clamp(0, max(int(w13.shape[0]) - 1, 0)))
    n = used.numel()
    if n == 0:
        return out
    ecount = w13.shape[0]
    # 专家 id 可能带 -1 等哨兵（或超出本地专家数），统一映射到 0 并把权重置零，
    # 避免 w13[used] 越界（线上曾因此 "illegal memory access"）。
    ok = (topk_ids >= 0) & (topk_ids < ecount)
    ids = torch.where(ok, topk_ids, torch.zeros_like(topk_ids))
    wts = topk_weights * ok.to(topk_weights.dtype)
    flat = ids.reshape(-1).long()
    sm = torch.searchsorted(used.long(), flat)          # 全局：每个 slot 属于哪个 used 专家
    S = flat.numel()
    for c0 in range(0, n, chunk):
        c1 = min(n, c0 + chunk)
        c = c1 - c0
        sel = (sm >= c0) & (sm < c1)
        slots = sel.nonzero().flatten()                 # 本块的全局 slot id
        k = slots.numel()
        if k == 0:
            continue
        sm_c = sm[slots] - c0                           # 块内专家序号 [k]
        cnt = torch.bincount(sm_c, minlength=c)         # [c]
        assert int(cnt.sum()) == k, (int(cnt.sum()), k)  # 守卫：不丢不重
        m = int(cnt.max().item())
        m_pad = max(1, 1 << (m - 1).bit_length())          # 不设上限：真实路由有热点专家（>256）
        order = torch.argsort(sm_c, stable=True)        # 对 k 排序
        sorted_slots = slots[order]
        starts = torch.cumsum(cnt, 0) - cnt
        pos = torch.arange(k, device=device) - starts[sm_c[order]]
        bucket = torch.zeros((c, m_pad), dtype=torch.long, device=device)
        bucket[sm_c[order], pos] = sorted_slots         # 存全局 slot id
        valid = torch.arange(m_pad, device=device)[None, :] < cnt[:, None]
        tok = bucket // topk
        xb = hidden_states[tok] * valid.unsqueeze(-1).to(hidden_states.dtype)
        d13 = dequant_packed(w13[c0:c1] if False else w13[used[c0:c1]], s13[c0:c1] if False else s13[used[c0:c1]])
        d2 = dequant_packed(w2[used[c0:c1]], s2[used[c0:c1]])
        h = torch.bmm(xb, d13.transpose(1, 2))
        g = h[..., 0::2]
        u = h[..., 1::2]
        act = torch.nn.functional.silu(g) * u
        y = torch.bmm(act, d2.transpose(1, 2))
        wv = wts.reshape(-1)[bucket] * valid.to(wts.dtype)
        contrib = y * wv.to(y.dtype).unsqueeze(-1)
        out.index_add_(0, tok.reshape(-1), contrib.reshape(-1, H))
        del d13, d2, xb, h, act, y, contrib
    return out
