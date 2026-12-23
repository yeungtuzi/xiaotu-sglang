"""烟雾测试②：fp8 分页解码内核（decode 主路径）在 MUSA 上对拍。

KV 布局（由参考内核源码确定）：
  每个 block = block_size * 576 字节的 token 数据 + block_size * 8 字节的 scale 区
  单个 token：448 字节 fp8(e4m3) + 64 个 bf16（128 字节）+ 8 字节 e8m0 block scale（每 64 维一个）
"""
import sys
sys.path.insert(0, "/h/shim")
import torch
from vllm.v1.attention.backends.mla.sparse_mla_kernels import (
    accumulate_fp8ds_paged_sparse_mla_attention_chunk_multihead as decode_chunk,
)

torch.manual_seed(0)
dev = "musa"
T, H = 4, 2
FP8_DIM, ROPE_DIM, SCALE_DIM = 448, 64, 8
TOKEN_BYTES = FP8_DIM + ROPE_DIM * 2          # 576
BLOCK = 64
NUM_BLOCKS = 8

seq_lens = torch.tensor([100, 80, 60, 40], dtype=torch.int32, device=dev)
gather_lens = torch.tensor([100, 80, 60, 40], dtype=torch.int32, device=dev)
# 逻辑块 → 物理块（简单映射）
block_table = torch.arange(NUM_BLOCKS, dtype=torch.int32, device=dev).repeat(T, 1)
block_table = block_table[:, :4]

cache = torch.zeros(NUM_BLOCKS, BLOCK * TOKEN_BYTES + BLOCK * SCALE_DIM, dtype=torch.uint8, device=dev)
vals_fp8 = (torch.rand(NUM_BLOCKS, BLOCK, FP8_DIM, device=dev) * 2 - 1)
vals_fp8_u8 = vals_fp8.to(torch.float8_e4m3fn).view(torch.uint8)
vals_rope = (torch.randn(NUM_BLOCKS, BLOCK, ROPE_DIM, device=dev, dtype=torch.float32) * 0.5).to(torch.bfloat16)
scales = torch.full((NUM_BLOCKS, BLOCK, SCALE_DIM), 127, dtype=torch.uint8, device=dev)  # 2^0

for b in range(NUM_BLOCKS):
    base = b * (BLOCK * TOKEN_BYTES + BLOCK * SCALE_DIM)
    cache[b, : BLOCK * TOKEN_BYTES].view(BLOCK, TOKEN_BYTES)[:, :FP8_DIM] = vals_fp8_u8[b]
    cache[b, : BLOCK * TOKEN_BYTES].view(BLOCK, TOKEN_BYTES)[:, FP8_DIM:].view(torch.bfloat16)[:, :] = vals_rope[b]
    cache[b, BLOCK * TOKEN_BYTES :].view(BLOCK, SCALE_DIM)[:, :] = scales[b]

q = (torch.randn(T, H, FP8_DIM + ROPE_DIM, device=dev, dtype=torch.float32) * 0.1).to(torch.bfloat16)
scale = 1.0 / (512 ** 0.5)

max_score = torch.full((T, H), float("-inf"), device=dev, dtype=torch.float32)
denom = torch.zeros(T, H, device=dev, dtype=torch.float32)
acc = torch.zeros(T, H, FP8_DIM + ROPE_DIM, device=dev, dtype=torch.float32)

decode_chunk(q, cache, seq_lens, gather_lens, block_table, BLOCK, scale,
             max_score, denom, acc, 0, 256, 2)
out = acc / denom.unsqueeze(-1)

# torch 参考
ref = torch.zeros_like(out)
for t in range(T):
    L = gather_lens[t].item()
    pos = torch.arange(seq_lens[t].item() - L, seq_lens[t].item())
    blk = block_table[t, pos // BLOCK].long()
    pin = pos % BLOCK
    k_fp8 = cache[blk, pin].view(torch.float8_e4m3fn).float() if False else None
    rows = torch.stack([cache[b, p * TOKEN_BYTES : (p + 1) * TOKEN_BYTES] for b, p in zip(blk.tolist(), pin.tolist())])
    kv_fp8 = rows[:, :FP8_DIM].view(torch.float8_e4m3fn).float()
    sc = torch.stack([cache[b, BLOCK * TOKEN_BYTES + p * SCALE_DIM : BLOCK * TOKEN_BYTES + (p + 1) * SCALE_DIM]
                      for b, p in zip(blk.tolist(), pin.tolist())]).view(torch.uint8).float()
    kv_fp8 = kv_fp8 * torch.pow(2.0, sc - 127.0).repeat_interleave(64, dim=-1)[:, :FP8_DIM]
    kv_rope = rows[:, FP8_DIM:].view(torch.bfloat16)[:, :ROPE_DIM].float()
    kv = torch.cat([kv_fp8, kv_rope], dim=-1)
    for h in range(H):
        s = (q[t, h].float() @ kv.T) * scale
        p_ = torch.softmax(s, dim=-1)
        ref[t, h] = p_ @ kv

err = (out - ref).abs().max().item()
rel = err / ref.abs().max().item()
print(f"max_abs_err={err:.5f}  rel={rel:.5f}")
print("PASS" if rel < 5e-2 else "FAIL")
