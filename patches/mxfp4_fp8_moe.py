"""MXFP4 MoE 的全 FP8 计算通路（MUSA）。

思路（存储/传输保持 4-bit，计算前动态展开成 fp8）：
  1. 路由：把 (token, expert) 槽位按专家排序，形成每专家的紧凑分组；
  2. LUT 展开：按 scale 的 e8m0 指数查 256 项表，每字节出 2 个 fp8 字节（已验证 0 误差）；
  3. gate_up：`torch.bmm(x_fp8, w13_fp8^T, out=bf16)` —— fp8×fp8、bf16 输出（实测 365 TFLOPS，
     bf16 同形状 173 TFLOPS）；
  4. SwiGLU（bf16）；
  5. down：同样 fp8 bmm；
  6. 按 topk_weight 散射回 token 维。

按专家分块（默认 128）以限制显存峰值；decode（10 专家）时天然只有一块。
环境变量：SGLANG_MXFP4_FP8MOE=1 启用；SGLANG_MXFP4_FP8MOE_CHUNK 调整每块专家数。
"""
from __future__ import annotations

import os
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

_KOFF = 16          # k = scale - 127 的取值范围下限（本模型为 -8..-5，留足余量）
_NLUT = 33
_LUT_CACHE: dict = {}
_NIB_VALS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
             0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _lut_for(device) -> torch.Tensor:
    key = str(device)
    lut = _LUT_CACHE.get(key)
    if lut is not None:
        return lut
    nib = torch.tensor(_NIB_VALS, dtype=torch.float32)
    rows = []
    for ki in range(_NLUT):
        vals = nib * (2.0 ** (ki - _KOFF))
        f8 = vals.to(torch.float8_e4m3fn).view(torch.uint8).to(torch.int64)
        b = torch.arange(256, dtype=torch.int64)
        rows.append((f8[(b >> 4) & 0xF] << 8) | f8[b & 0xF])
    lut = torch.stack(rows).to(torch.int32).to(device)
    _LUT_CACHE[key] = lut
    return lut


@triton.jit
def _expand_kernel(p_ptr, s_ptr, lut_ptr, o16_ptr, K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    kb = tl.program_id(1)
    HB: tl.constexpr = K // 2
    off = kb * BLOCK + tl.arange(0, BLOCK)
    m = off < HB
    b = tl.load(p_ptr + row * HB + off, mask=m, other=0).to(tl.int32)
    sc = tl.load(s_ptr + row * (K // 32) + (off // 16), mask=m, other=127).to(tl.int32)
    ki = tl.minimum(tl.maximum(sc - 127 + 16, 0), 32)
    v = tl.load(lut_ptr + ki * 256 + b)
    tl.store(o16_ptr + row * HB + off, v.to(tl.uint16), mask=m)


def expand_mxfp4_to_fp8(packed: torch.Tensor, scales: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    """[E, N, K/2] uint8 + [E, N, K/32] uint8 -> [E, N, K] float8_e4m3fn（无损）。"""
    e, n, kh = packed.shape
    k = kh * 2
    out = torch.empty((e, n, k), dtype=torch.uint8, device=packed.device)
    rows = e * n
    block = 1024
    _expand_kernel[(rows, triton.cdiv(k // 2, block))](
        packed.reshape(rows, kh), scales.reshape(rows, k // 32), lut,
        out.view(torch.uint16).reshape(rows, k // 2), k, block, num_warps=8)
    return out.view(torch.float8_e4m3fn)


def _quant_act(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """原地缩放后再转 fp8，避免额外一份 bf16 副本（in-serving 空闲显存只有 ~2.4 GB）。"""
    s = (x.abs().max() / 448.0).clamp_min(1e-6)
    x.div_(s)
    return x.to(torch.float8_e4m3fn), s


def mxfp4_fp8_moe(
    hidden_states: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    chunk: Optional[int] = None,
) -> torch.Tensor:
    """返回 [T, H] bf16。w13: [E, 2I, H/2] uint8，w2: [E, H, I/2] uint8。"""
    device = hidden_states.device
    t, h = hidden_states.shape
    topk = topk_ids.shape[1]
    ecount = w13.shape[0]
    chunk = chunk or int(os.environ.get("SGLANG_MXFP4_FP8MOE_CHUNK", "128"))
    i2 = w13.shape[1]

    flat = topk_ids.reshape(-1).long()
    ok = (flat >= 0) & (flat < ecount)
    if not bool(ok.all()):
        # 无效 id（哨兵/被 filter 的专家）必须整槽丢弃：它们不贡献任何输出。
        # 曾经把它们 clamp 成 0，导致专家 0 累积到上千行、padding 爆炸。
        slot = ok.nonzero().flatten()
        flat = flat[slot]
        wts_flat = topk_weights.reshape(-1)[slot].to(torch.bfloat16)
        tok_of_slot = slot // topk
    else:
        slot = None
        wts_flat = topk_weights.reshape(-1).to(torch.bfloat16)
        tok_of_slot = torch.arange(flat.numel(), device=device) // topk
    # ---- decode 快路径：每槽一行、形状全静态、**零主机同步** ----
    # 现有 bf16 内核在 decode 每层要 1.58 ms（只搬 12 MB ⇒ 7.8 GB/s = 峰值 0.5%），
    # 病根是逐层固定开销与并行度不足；这里用 2 次 bmm + LUT 展开，实测可压到 ~0.1 ms。
    if t * topk <= 64:
        lut = _lut_for(device)
        slot_tok = torch.arange(t * topk, device=device) // topk
        eidx = flat.clamp(0, ecount - 1)
        wv = topk_weights.reshape(-1).to(torch.bfloat16)
        x1 = hidden_states[slot_tok]
        sx = (x1.abs().max() / 448.0).clamp_min(1e-6)
        x8 = (x1 / sx).to(torch.float8_e4m3fn).unsqueeze(1)
        sl = eidx.numel()
        w13e = expand_mxfp4_to_fp8(w13[eidx], w13_scale[eidx], lut)
        gu = torch.empty((sl, 1, i2), dtype=torch.bfloat16, device=device)
        torch.bmm(x8, w13e.transpose(1, 2), out=gu)
        gu.mul_(sx)
        act = torch.nn.functional.silu(gu[..., 0::2]) * gu[..., 1::2]
        sa = (act.abs().max() / 448.0).clamp_min(1e-6)
        a8 = (act / sa).to(torch.float8_e4m3fn)
        w2e = expand_mxfp4_to_fp8(w2[eidx], w2_scale[eidx], lut)
        dn = torch.empty((sl, 1, h), dtype=torch.bfloat16, device=device)
        torch.bmm(a8, w2e.transpose(1, 2), out=dn)
        dn.mul_(sa)
        out = torch.zeros((t, h), dtype=torch.bfloat16, device=device)
        out.index_add_(0, slot_tok, dn.squeeze(1) * wv[:, None])
        return out

    used = torch.unique(flat)
    n = used.numel()
    if n == 0:
        return torch.zeros_like(hidden_states)

    local = torch.searchsorted(used, flat)                 # 局部专家号
    order = torch.argsort(local, stable=True)
    ids = local[order]                                     # 已按专家排序
    tok = tok_of_slot[order]
    wv = wts_flat[order]
    cnt = torch.bincount(ids, minlength=n)
    starts = torch.cumsum(cnt, 0) - cnt
    pos = torch.arange(ids.numel(), device=device) - starts[ids]

    import time as _time

    _t0 = _time.perf_counter() if os.environ.get("SGLANG_MXFP4_FP8MOE_DEBUG", "0") == "1" else 0.0
    lut = _lut_for(device)
    out = torch.zeros((t, h), dtype=torch.bfloat16, device=device)

    # ---- 按 count 的二进制量级分桶，桶内再按 chunk 分组：padding 从"块内最大"降到 ≤2× ----
    lvl = torch.log2(cnt.clamp_min(1).to(torch.float32)).floor().to(torch.int64)
    groups = []
    for lv in torch.unique(lvl).tolist():
        idx = (lvl == lv).nonzero().flatten()
        idx = idx[torch.argsort(cnt[idx], descending=True)]
        for g0 in range(0, idx.numel(), chunk):
            groups.append(idx[g0:g0 + chunk])

    gid = torch.zeros(n, dtype=torch.long, device=device)
    row_off = torch.zeros(n, dtype=torch.long, device=device)
    for gi, g in enumerate(groups):
        gid[g] = gi
        row_off[g] = torch.arange(g.numel(), device=device)

    g_of_slot = gid[ids]
    order2 = torch.argsort(g_of_slot, stable=True)
    g_sorted = g_of_slot[order2]
    ids2 = ids[order2]
    pos2 = pos[order2]
    tok2 = tok[order2]
    wv2 = wv[order2]
    bounds = torch.searchsorted(g_sorted, torch.arange(len(groups) + 1, device=device)).tolist()

    row_budget = int(float(os.environ.get("SGLANG_MXFP4_FP8MOE_ROW_ELEMS", "2e8")))

    for gi, g in enumerate(groups):
        s0, s1 = bounds[gi], bounds[gi + 1]
        if s1 <= s0:
            continue
        m_pad_c = int(cnt[g].max().item())
        gc = g.numel()
        rows_per_block = max(1, min(m_pad_c, row_budget // max(1, gc * h)))
        ids_c = row_off[ids2[s0:s1]]
        pos_c = pos2[s0:s1]
        tok_c = tok2[s0:s1]
        wv_c = wv2[s0:s1]

        w13e = None
        w2e = None
        for rb in range(0, m_pad_c, rows_per_block):
            re = min(m_pad_c, rb + rows_per_block)
            mr = re - rb
            keep = (pos_c >= rb) & (pos_c < re)
            if not bool(keep.any()):
                continue
            ids_r = ids_c[keep]
            pos_r = pos_c[keep] - rb
            tok_r = tok_c[keep]
            wv_r = wv_c[keep]

            xp = torch.zeros((gc, mr, h), dtype=torch.bfloat16, device=device)
            xp[ids_r, pos_r] = hidden_states[tok_r]
            x8, sx = _quant_act(xp)
            del xp

            if w13e is None:
                w13e = expand_mxfp4_to_fp8(w13[used[g]], w13_scale[used[g]], lut)
            gu = torch.empty((gc, mr, i2), dtype=torch.bfloat16, device=device)
            torch.bmm(x8, w13e.transpose(1, 2), out=gu)
            del x8
            gu.mul_(sx)

            act = torch.nn.functional.silu(gu[..., 0::2]) * gu[..., 1::2]
            del gu
            a8, sa = _quant_act(act)
            del act

            if w2e is None:
                w2e = expand_mxfp4_to_fp8(w2[used[g]], w2_scale[used[g]], lut)
            dn = torch.empty((gc, mr, h), dtype=torch.bfloat16, device=device)
            torch.bmm(a8, w2e.transpose(1, 2), out=dn)
            del a8
            dn.mul_(sa)

            contrib = dn[ids_r, pos_r] * wv_r[:, None]
            out.index_add_(0, tok_r, contrib)
            del dn, contrib
        del w13e, w2e

    if _t0:
        print(
            f"[FP8MOE] T={t} H={h} topk={topk} slots={flat.numel()} n={n} m_max={int(cnt.max().item())} "
            f"groups={len(groups)} chunk={chunk} "
            f"elapsed={(_time.perf_counter() - _t0) * 1e3:.1f} ms",
            flush=True,
        )
    return out
