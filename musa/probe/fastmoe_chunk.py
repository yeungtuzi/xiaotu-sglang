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


def fast_moe(hidden_states, w13, s13, w2, s2, topk_weights, topk_ids, chunk=128):
    T, H = hidden_states.shape
    topk = topk_ids.shape[1]
    device = hidden_states.device
    out = torch.zeros_like(hidden_states)
    used = torch.unique(topk_ids)
    n = used.numel()
    if n == 0:
        return out
    flat = topk_ids.reshape(-1).long()
    slot_map_all = torch.searchsorted(used.long(), flat)
    counts_all = torch.bincount(slot_map_all, minlength=n)
    order_all = torch.argsort(slot_map_all, stable=True)
    starts_all = torch.cumsum(counts_all, 0) - counts_all
    pos_all = torch.arange(flat.numel(), device=device) - starts_all[slot_map_all[order_all]]
    for c0 in range(0, n, chunk):
        c1 = min(n, c0 + chunk)
        sel = used[c0:c1]
        m = int(counts_all[c0:c1].max().item())
        m_pad = min(256, max(1, 1 << (m - 1).bit_length()))
        d13 = dequant_packed(w13[sel], s13[sel])          # [c, 2I, H]
        d2 = dequant_packed(w2[sel], s2[sel])             # [c, H, I]
        mask = (slot_map_all >= c0) & (slot_map_all < c1)
        sm = slot_map_all[mask] - c0
        ord_m = torch.argsort(sm, stable=True)
        slots = mask.nonzero().flatten()[ord_m]
        cnt = torch.bincount(sm, minlength=c1 - c0)
        st = torch.cumsum(cnt, 0) - cnt
        pos = torch.arange(sm.numel(), device=device) - st[sm[ord_m]]
        bucket = torch.zeros((c1 - c0, m_pad), dtype=torch.long, device=device)
        bucket[sm[ord_m], pos] = slots
        valid = torch.arange(m_pad, device=device)[None, :] < cnt[:, None]
        tok = bucket // topk
        xb = hidden_states[tok] * valid.unsqueeze(-1).to(hidden_states.dtype)
        h = torch.bmm(xb, d13.transpose(1, 2))
        g = h[..., 0::2]
        u = h[..., 1::2]
        act = torch.nn.functional.silu(g) * u
        y = torch.bmm(act, d2.transpose(1, 2))
        wv = topk_weights.reshape(-1)[bucket] * valid.to(topk_weights.dtype)
        contrib = y * wv.to(y.dtype).unsqueeze(-1)
        out.index_add_(0, tok.reshape(-1), contrib.reshape(-1, H))
        del d13, d2, xb, h, act, y, contrib
    return out
