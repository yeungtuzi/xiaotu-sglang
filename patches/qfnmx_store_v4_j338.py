"""V4 block-layout KV cache store (pure torch, avoids Triton-MUSA fp8 cast crash)."""
from __future__ import annotations

import torch

NOPE_DIM = 448
ROPE_DIM = 64
TOKEN_BYTES = 576      # 448 fp8 + 128 bf16 rope
SCALE_DIM = 8          # 7 ue8m0 scales + 1 pad byte
GROUP = 64
FP8_MAX = 448.0


def store_v4(
    input: torch.Tensor,        # [T, 512] bf16
    cache: torch.Tensor,        # uint8 paged cache [num_blocks, block_stride]
    indices: torch.Tensor,      # [T] int32/64
    page_size: int,
) -> None:
    T = input.shape[0]
    if T == 0:
        return
    assert input.shape[1] == NOPE_DIM + ROPE_DIM, f"unexpected head dim {input.shape[1]}"

    idx = indices.to(torch.int64).view(-1)
    if idx.numel() != T:
        raise RuntimeError(f"store_v4: indices {idx.numel()} != T {T}")

    # Filter negative (unallocated) KV slots before vectorized index_copy_.
    neg = idx < 0
    if bool(neg.any()):
        keep = ~neg
        input = input[keep]
        idx = idx[keep]
        T = input.shape[0]
        if T == 0:
            return

    x = input.to(torch.float32)
    nope, rope = x[:, :NOPE_DIM], input[:, NOPE_DIM:].contiguous()

    blocks = nope.view(T, NOPE_DIM // GROUP, GROUP)
    amax = blocks.abs().amax(dim=-1)
    exp = torch.where(
        amax > 0,
        torch.ceil(torch.log2(amax / FP8_MAX)),
        torch.full_like(amax, -127.0),
    ).clamp(-127, 127)
    scale = torch.exp2(exp)
    q = (blocks / scale.unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    q_bytes = q.view(torch.uint8).view(T, NOPE_DIM).contiguous()
    scale_bytes = (exp + 127).to(torch.uint8)

    block_idx = idx // page_size
    pos = idx % page_size
    block_base = block_idx * cache.stride(0)
    flat = cache.reshape(-1)
    # Canonical block layout: [page_size*576 data][page_size*8 scale][page_size pad].
    data_base = block_base + pos * TOKEN_BYTES
    s_base = block_base + page_size * TOKEN_BYTES + pos * SCALE_DIM

    rope_bytes = rope.view(torch.uint8).view(T, ROPE_DIM * 2)
    src = torch.cat([q_bytes, rope_bytes], dim=1)
    cols = torch.arange(TOKEN_BYTES, device=flat.device)
    flat.index_copy_(0, (data_base[:, None] + cols[None, :]).reshape(-1), src.reshape(-1))

    pad = torch.full((T, 1), 127, dtype=torch.uint8, device=flat.device)
    src_s = torch.cat([scale_bytes, pad], dim=1)
    s_cols = torch.arange(SCALE_DIM, device=flat.device)
    flat.index_copy_(0, (s_base[:, None] + s_cols[None, :]).reshape(-1), src_s.reshape(-1))