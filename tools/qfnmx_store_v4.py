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

    for t in range(T):
        base = block_idx[t].item() * block_stride + pos[t].item() * TOKEN_BYTES
        flat[base : base + NOPE_DIM] = q_bytes[t]
        flat[base + NOPE_DIM : base + TOKEN_BYTES] = rope[t].view(torch.uint8)
        # 实测 cache 是"每 token 交错"布局：[num_blocks, page_size, 1, 584]，
        # 即每个 token 的 584 字节里，[576:584) 就是它自己的 8 个 scale 字节。
        s_base = base + TOKEN_BYTES
        flat[s_base : s_base + 7] = scale_bytes[t]
        flat[s_base + 7] = 127                              # 第 8 字节填充为 1.0 的指数
