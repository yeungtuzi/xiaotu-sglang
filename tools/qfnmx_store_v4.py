"""V4 布局的 KV cache 写入（纯 torch，绕开 Triton-MUSA 的 fp8 cast 崩溃）。

V4 布局（每 token 584 字节）：
  [0, 448)     : nope 部分，fp8 e4m3，每 64 个值共用一个 ue8m0 block scale（共 7 个）
  [448, 576)   : rope 部分，64 个 bf16（原样存）
  scale 区      : 每个 block 末尾 `page_size * 8` 字节，token t 的 8 个字节（7 个 scale + 1 填充）
每个 block 的总字节按 576 对齐（`ceil(page_size*584/576)*576`），所以 stride 从张量本身取。
"""
from __future__ import annotations

import torch

NOPE_DIM = 448
ROPE_DIM = 64
TOKEN_BYTES = 576
SCALE_DIM = 8
GROUP = 64
FP8_MAX = 448.0


def store_v4(
    input: torch.Tensor,        # [T, 512] bf16（已 norm + rope）
    cache: torch.Tensor,        # uint8 paged cache，形状 [num_blocks, block_stride]
    indices: torch.Tensor,      # [T] int32/64，token 的全局槽位
    page_size: int,
) -> None:
    T = input.shape[0]
    if T == 0:
        return
    assert input.shape[1] == NOPE_DIM + ROPE_DIM, f"unexpected head dim {input.shape[1]}"

    x = input.to(torch.float32)
    nope, rope = x[:, :NOPE_DIM], input[:, NOPE_DIM:].contiguous()

    # 每 64 个值一个 ue8m0 scale：scale = 2^ceil(log2(amax / 448))
    blocks = nope.view(T, NOPE_DIM // GROUP, GROUP)
    amax = blocks.abs().amax(dim=-1)                      # [T, 7]
    exp = torch.where(
        amax > 0,
        torch.ceil(torch.log2(amax / FP8_MAX)),
        torch.full_like(amax, -127.0),
    ).clamp(-127, 127)                                     # ue8m0 指数（带 bias 127）
    scale = torch.exp2(exp)                                # [T, 7]
    q = (blocks / scale.unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    q_bytes = q.view(torch.uint8).view(T, NOPE_DIM).contiguous()
    scale_bytes = (exp + 127).to(torch.uint8)              # [T, 7]

    idx = indices.to(torch.int64).view(-1)
    block_idx = (idx // page_size)
    pos = (idx % page_size)
    block_stride = cache.stride(0)
    flat = cache.reshape(-1)          # 按字节展平（cache 是 [num_blocks, block_stride]）

    import os as _os

    if _os.environ.get("QFNMX_STORE_V4_VECTOR", "0") != "1":
        # 逐 token 路径（与验证过 C3=0 的版本完全一致，默认保留）
        for t in range(T):
            b = block_idx[t].item() * block_stride + pos[t].item() * TOKEN_BYTES
            flat[b : b + NOPE_DIM] = q_bytes[t]
            flat[b + NOPE_DIM : b + TOKEN_BYTES] = rope[t].view(torch.uint8)
            sb_ = b + TOKEN_BYTES
            flat[sb_ : sb_ + 7] = scale_bytes[t]
            flat[sb_ + 7] = 127
        return

    # 向量化写入（原来是逐 token 的 python 循环：T=2048 时 ~19 s，占整个 prefill 的 40%）
    base = block_idx * block_stride + pos * TOKEN_BYTES          # [T]
    rope_bytes = rope.view(torch.uint8).view(T, ROPE_DIM * 2)
    src = torch.cat([q_bytes, rope_bytes], dim=1)                # [T, 576]
    cols = torch.arange(TOKEN_BYTES, device=flat.device)
    flat.index_copy_(0, (base[:, None] + cols[None, :]).reshape(-1), src.reshape(-1))

    pad = torch.full((T, 1), 127, dtype=torch.uint8, device=flat.device)
    src_s = torch.cat([scale_bytes, pad], dim=1)                 # [T, 8]
    s_cols = torch.arange(SCALE_DIM, device=flat.device)
    s_idx = (base[:, None] + TOKEN_BYTES + s_cols[None, :]).reshape(-1)
    flat.index_copy_(0, s_idx, src_s.reshape(-1))
