"""烟雾测试③：带 top-k 全局槽位索引的 fp8 解码内核（DSv4 真实解码的稀疏段）在 MUSA 上对拍。"""
import sys
sys.path.insert(0, "/h/shim")
import torch
from vllm.v1.attention.backends.mla.sparse_mla_kernels import (
    accumulate_fp8ds_global_slots_sparse_mla_attention_chunk_multihead as slots_chunk,
)

torch.manual_seed(1)
dev = "musa"
T, H = 4, 2
FP8_DIM, ROPE_DIM, SCALE_DIM = 448, 64, 8
TOKEN_BYTES = FP8_DIM + ROPE_DIM * 2
BLOCK = 64
NUM_BLOCKS = 8
C = 96  # 候选槽位数

lens = torch.tensor([96, 72, 48, 24], dtype=torch.int32, device=dev)
slot_ids = torch.randint(0, NUM_BLOCKS * BLOCK, (T, C), dtype=torch.int32, device=dev)
# 超出 lens 的位置填 -1（内核按 -1 跳过）
for t in range(T):
    slot_ids[t, lens[t].item():] = -1

cache = torch.zeros(NUM_BLOCKS, BLOCK * TOKEN_BYTES + BLOCK * SCALE_DIM, dtype=torch.uint8, device=dev)
vals_fp8_u8 = (torch.rand(NUM_BLOCKS, BLOCK, FP8_DIM, device=dev) * 2 - 1).to(torch.float8_e4m3fn).view(torch.uint8)
vals_rope = (torch.randn(NUM_BLOCKS, BLOCK, ROPE_DIM, device=dev) * 0.5).to(torch.bfloat16)
for b in range(NUM_BLOCKS):
    cache[b, : BLOCK * TOKEN_BYTES].view(BLOCK, TOKEN_BYTES)[:, :FP8_DIM] = vals_fp8_u8[b]
    cache[b, : BLOCK * TOKEN_BYTES].view(BLOCK, TOKEN_BYTES)[:, FP8_DIM:].view(torch.bfloat16)[:, :ROPE_DIM] = vals_rope[b]
    cache[b, BLOCK * TOKEN_BYTES :].view(BLOCK, SCALE_DIM)[:] = 127

q = (torch.randn(T, H, FP8_DIM + ROPE_DIM, device=dev, dtype=torch.float32) * 0.1).to(torch.bfloat16)
scale = 1.0 / (512 ** 0.5)
max_score = torch.full((T, H), float("-inf"), device=dev, dtype=torch.float32)
denom = torch.zeros(T, H, device=dev, dtype=torch.float32)
acc = torch.zeros(T, H, FP8_DIM + ROPE_DIM, device=dev, dtype=torch.float32)

slots_chunk(q, cache, slot_ids, lens, BLOCK, scale, max_score, denom, acc, 0, 2)
out = acc / denom.unsqueeze(-1)

ref = torch.zeros_like(out)
for t in range(T):
    n = lens[t].item()
    ids = slot_ids[t, :n].long()
    blk = ids // BLOCK
    pin = ids % BLOCK
    rows = torch.stack([cache[b, p * TOKEN_BYTES : (p + 1) * TOKEN_BYTES] for b, p in zip(blk.tolist(), pin.tolist())])
    kv_fp8 = rows[:, :FP8_DIM].view(torch.float8_e4m3fn).float()
    sc = torch.stack([cache[b, BLOCK * TOKEN_BYTES + p * SCALE_DIM : BLOCK * TOKEN_BYTES + (p + 1) * SCALE_DIM]
                      for b, p in zip(blk.tolist(), pin.tolist())]).view(torch.uint8).float()
    kv_fp8 = kv_fp8 * torch.pow(2.0, sc - 127.0).repeat_interleave(64, dim=-1)[:, :FP8_DIM]
    kv_rope = rows[:, FP8_DIM:].view(torch.bfloat16)[:, :ROPE_DIM].float()
    kv = torch.cat([kv_fp8, kv_rope], dim=-1)
    for h in range(H):
        s = (q[t, h].float() @ kv.T) * scale
        ref[t, h] = torch.softmax(s, dim=-1) @ kv

err = (out - ref).abs().max().item()
rel = err / ref.abs().max().item()
print(f"max_abs_err={err:.5f}  rel={rel:.5f}")
print("PASS" if rel < 5e-2 else "FAIL")
