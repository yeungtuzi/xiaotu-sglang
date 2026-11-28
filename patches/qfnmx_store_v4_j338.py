"""V4 布局的 KV cache 写入（纯 torch，绕开 Triton-MUSA 的 fp8 cast 崩溃）。

每 token 的**数据区**都是 584 字节语义：
  [0, 448)     : nope 部分，fp8 e4m3，每 64 个值共用一个 ue8m0 block scale（共 7 个）
  [448, 576)   : rope 部分，64 个 bf16（原样存）
然后 7 个 scale 字节 + 1 个填充字节放在哪里，取决于布局：

  legacy（历史版本，C3=0 已验证可用，但 scale 位置是"猜"的）
      每 token 占 584 字节连续排布：token 数据 576 + scale 紧跟在 token 之后 8 字节
      → 块 stride 只用到 num_blocks*block_stride 里的一部分

  block（**qsa 源码里的权威定义**，见 kernels/ops/attention/dsv4/dequant_k_cache.py）
      bytes_per_page = cache.shape[-1]              # 149760 = 147456 + 2048 + 256
      s_offset_bytes = page_size * NOPE_ROPE_BYTES  # page_size * 576
      块内 = [page_size*576 数据][page_size*8 scale][page_size 字节 padding]

通过环境变量选择：
  QFNMX_STORE_LAYOUT=legacy|block   （默认 legacy，保持已验证行为）
  QFNMX_STORE_V4_VECTOR=1           打开向量化写入（默认 0）
"""
from __future__ import annotations

import os

import torch

NOPE_DIM = 448
ROPE_DIM = 64
TOKEN_BYTES = 576      # 每 token 数据区字节数（448 fp8 + 128 bf16 rope）
SCALE_DIM = 8          # 7 个 ue8m0 scale + 1 个填充字节
GROUP = 64
FP8_MAX = 448.0

_DEBUG_PTR = [False]
_DEBUG_IDX = [False]


def _layout() -> str:
    return os.environ.get("XTS_STORE_LAYOUT", os.environ.get("QFNMX_STORE_LAYOUT", "legacy"))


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

    # J262：调试开关——在写入前强制同步，把「真正踩坏内存的那一步」暴露在它自己的调用点，
    # 而不是被异步掩盖到后面的某个无辜调用上。
    if os.environ.get("XTS_KV_SYNC", os.environ.get("QFNMX_KV_SYNC", "0")) == "1":
        torch.musa.synchronize()

    idx = indices.to(torch.int64).view(-1)
    if idx.numel() != T:
        raise RuntimeError(f"store_v4: indices {idx.numel()} != T {T}")

    # ⛔ **必须先滤掉负槽位**：SGLang 的 out_loc 里可能带 -1（该 token 尚未分配 KV 槽，
    #    例如 chunked prefill 的填充位）。循环版写 `flat[-N:]` 只会静默回绕写错位置；
    #    而向量化版 `index_copy_` 遇到负索引 = **非法访存**（2026-11-24 实测：8192 token
    #    第二次 prefill 直接 `MUSA error: an illegal memory access was encountered`）。
    neg = idx < 0
    n_neg = int(neg.sum())
    if n_neg:
        keep = ~neg
        input = input[keep]
        idx = idx[keep]
        T = input.shape[0]
        if T == 0:
            return
    if os.environ.get("QFNMX_WHO_READS") == "1" and not _DEBUG_IDX[0]:
        _DEBUG_IDX[0] = True
        print(
            f"[who] store idx: n={idx.numel()} neg={n_neg} "
            f"min={int(idx.min())} max={int(idx.max())}",
            flush=True,
        )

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

    block_idx = (idx // page_size)
    pos = (idx % page_size)
    block_stride = cache.stride(0)
    flat = cache.reshape(-1)          # 按字节展平（cache 是 [num_blocks, block_stride]）
    layout = _layout()

    if os.environ.get("QFNMX_WHO_READS") == "1" and not _DEBUG_PTR[0]:
        _DEBUG_PTR[0] = True
        print(
            f"[who] store cache ptr={cache.data_ptr()} shape={tuple(cache.shape)} "
            f"stride={cache.stride()} page_size={page_size} layout={layout} T={T}",
            flush=True,
        )

    block_base = block_idx * block_stride
    n_flat = flat.numel()

    if layout == "block":
        # 权威布局：数据在块首按 pos*576 排，scale 在块尾按 pos*8 排
        data_base = block_base + pos * TOKEN_BYTES
        s_base = block_base + page_size * TOKEN_BYTES + pos * SCALE_DIM
    else:
        # legacy：数据按 pos*576 排，scale 紧跟在该 token 的数据之后（+576）
        # 注意：这里必须与历史版本逐字节一致（C3=0 的基线），不要改成 pos*584
        data_base = block_base + pos * TOKEN_BYTES
        s_base = data_base + TOKEN_BYTES

    # 地址越界检查（默认关，J338）：这 4 个 `int(t.max()/min())` 每个都是 device→host 同步，
    # 每层会把整条异步流水线**排空 4 次**，把 MoE/attention 的异步执行切碎
    # （采样：`store_v4` 占主线程 12%，其中大部分就是这些同步点）。
    # 需要排查布局问题时用 QFNMX_STORE_V4_CHECK=1 打开。
    if os.environ.get("QFNMX_STORE_V4_CHECK", "0") == "1":
        if int(data_base.max()) + TOKEN_BYTES > n_flat or int(data_base.min()) < 0:
            raise RuntimeError(
                f"store_v4({layout}): data 越界 [{int(data_base.min())}, "
                f"{int(data_base.max()) + TOKEN_BYTES}) vs n_flat={n_flat}"
            )
        if int(s_base.max()) + SCALE_DIM > n_flat or int(s_base.min()) < 0:
            raise RuntimeError(
                f"store_v4({layout}): scale 越界 [{int(s_base.min())}, "
                f"{int(s_base.max()) + SCALE_DIM}) vs n_flat={n_flat}"
            )

    if os.environ.get("XTS_STORE_V4_VECTOR", os.environ.get("QFNMX_STORE_V4_VECTOR", "1")) != "1":
        # 逐 token 路径（历史版本，C3=0 已验证；T=2048 时约 19 s）
        for t in range(T):
            b = int(data_base[t].item())
            flat[b : b + NOPE_DIM] = q_bytes[t]
            flat[b + NOPE_DIM : b + TOKEN_BYTES] = rope[t].view(torch.uint8)
            sb_ = int(s_base[t].item())
            flat[sb_ : sb_ + 7] = scale_bytes[t]
            flat[sb_ + 7] = 127
        return

    # 向量化写入：一次 index_copy_ 写完整层（700 token 约 0.58 ms，比循环快约 175×）
    rope_bytes = rope.view(torch.uint8).view(T, ROPE_DIM * 2)
    src = torch.cat([q_bytes, rope_bytes], dim=1)                # [T, 576]
    cols = torch.arange(TOKEN_BYTES, device=flat.device)
    flat.index_copy_(0, (data_base[:, None] + cols[None, :]).reshape(-1), src.reshape(-1))

    pad = torch.full((T, 1), 127, dtype=torch.uint8, device=flat.device)
    src_s = torch.cat([scale_bytes, pad], dim=1)                 # [T, 8]
    s_cols = torch.arange(SCALE_DIM, device=flat.device)
    flat.index_copy_(0, (s_base[:, None] + s_cols[None, :]).reshape(-1), src_s.reshape(-1))