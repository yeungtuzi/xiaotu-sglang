"""J235：把 store_v4 的 7 次 kernel 启动压成 1 个 Triton 散射 kernel。

store_v4 在 T=1 时要 0.92 ms（逐 token 的 slice/index_copy 组合），
而实际只写 584 字节。这里保持**完全相同的字节布局与量化公式**，
只把"写"这一步合成单 kernel。
"""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

NOPE_DIM = 448
ROPE_DIM = 64
TOKEN_BYTES = 576
SCALE_DIM = 8
GROUP = 64
FP8_MAX = 448.0


@triton.jit
def _scatter_kernel(q_ptr, rope_ptr, sc_ptr, flat_ptr, dbase_ptr, sbase_ptr,
                    NOPE: tl.constexpr, ROPE_B: tl.constexpr, SC: tl.constexpr,
                    BLOCK_N: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_S: tl.constexpr):
    t = tl.program_id(0)
    off = t.to(tl.int64)
    db = tl.load(dbase_ptr + off).to(tl.int64)
    sb = tl.load(sbase_ptr + off).to(tl.int64)
    bn = tl.arange(0, BLOCK_N)
    m = bn < NOPE
    q = tl.load(q_ptr + off * NOPE + bn, mask=m, other=0)
    tl.store(flat_ptr + db + bn, q, mask=m)
    br = tl.arange(0, BLOCK_R)
    r = tl.load(rope_ptr + off * ROPE_B + br)
    tl.store(flat_ptr + db + NOPE + br, r)
    bs = tl.arange(0, BLOCK_S)
    ms = bs < SC
    sv = tl.load(sc_ptr + off * SC + bs, mask=ms, other=0)
    tl.store(flat_ptr + sb + bs, sv, mask=ms)


def quantize_v4(input: torch.Tensor):
    """与 qfnmx_store_v4.py 的量化逐字节一致：返回 (q_bytes[T,448], scale_bytes[T,7], rope_bf16[T,64])."""
    x = input.to(torch.float32)
    nope, rope = x[:, :NOPE_DIM], input[:, NOPE_DIM:].contiguous()
    blocks = nope.view(input.shape[0], NOPE_DIM // GROUP, GROUP)
    amax = blocks.abs().amax(dim=-1)
    exp = torch.where(
        amax > 0,
        torch.ceil(torch.log2(amax / FP8_MAX)),
        torch.full_like(amax, -127.0),
    ).clamp(-127, 127)
    q = (blocks / torch.exp2(exp).unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q.view(torch.uint8).view(input.shape[0], NOPE_DIM).contiguous(), (exp + 127).to(torch.uint8), rope


def store_v4_fast(input: torch.Tensor, cache: torch.Tensor, indices: torch.Tensor, page_size: int) -> None:
    T = input.shape[0]
    if T == 0:
        return
    idx = indices.to(torch.int64).view(-1)
    neg = idx < 0
    if bool(neg.any()):
        keep = ~neg
        input = input[keep]
        idx = idx[keep]
        T = input.shape[0]
        if T == 0:
            return
    q_bytes, scale_bytes, rope = quantize_v4(input)
    layout = os.environ.get("QFNMX_STORE_LAYOUT", "legacy")
    block_base = (idx // page_size) * cache.stride(0)
    pos = idx % page_size
    data_base = block_base + pos * TOKEN_BYTES
    if layout == "block":
        s_base = block_base + page_size * TOKEN_BYTES + pos * SCALE_DIM
    else:
        s_base = data_base + TOKEN_BYTES
    rope_bytes = rope.view(torch.uint8).view(T, ROPE_DIM * 2)
    pad = torch.full((T, 1), 127, dtype=torch.uint8, device=input.device)
    sc8 = torch.cat([scale_bytes, pad], dim=1)
    flat = cache.reshape(-1)
    _scatter_kernel[(T,)](q_bytes, rope_bytes, sc8, flat, data_base, s_base,
                          NOPE=NOPE_DIM, ROPE_B=ROPE_DIM * 2, SC=SCALE_DIM,
                          BLOCK_N=512, BLOCK_R=ROPE_DIM * 2, BLOCK_S=SCALE_DIM, num_warps=1)
