"""对拍：交错布局（584B/token）的稀疏 MLA 解码内核 vs torch 参考。"""
import sys
sys.path.insert(0, "/h/sglang-qsa/python")
import torch
from sglang.kernels.ops.attention.dsv4.qfnmx_interleaved_mla import accumulate_interleaved_decode

torch.manual_seed(3)
dev = "musa"
T, H, D = 2, 4, 512
FP8_DIM, ROPE_DIM, SCALE_DIM = 448, 64, 8
TOKEN_BYTES = 584
PAGE = 256
NB = 4
C = 64

lens = torch.tensor([64, 33], dtype=torch.int32, device=dev)
slots = torch.randint(0, NB * PAGE, (T, C), dtype=torch.int32, device=dev)
for t in range(T):
    slots[t, lens[t].item():] = -1

cache = torch.zeros(NB, PAGE, 1, TOKEN_BYTES, dtype=torch.uint8, device=dev)
raw_fp8 = (torch.rand(NB * PAGE, FP8_DIM, device=dev) * 2 - 1).to(torch.float8_e4m3fn).view(torch.uint8)
raw_rope = (torch.randn(NB * PAGE, ROPE_DIM, device=dev) * 0.5).to(torch.bfloat16)
cache.view(NB * PAGE, TOKEN_BYTES)[:, :FP8_DIM] = raw_fp8
cache.view(NB * PAGE, TOKEN_BYTES)[:, FP8_DIM:FP8_DIM + 2 * ROPE_DIM].view(torch.bfloat16)[:, :ROPE_DIM] = raw_rope
cache.view(NB * PAGE, TOKEN_BYTES)[:, 576:584] = 127

q = (torch.randn(T, H, D, device=dev) * 0.1).to(torch.bfloat16)
scale = 1.0 / (D ** 0.5)
max_score = torch.full((T, H), float("-inf"), dtype=torch.float32, device=dev)
denom = torch.zeros((T, H), dtype=torch.float32, device=dev)
acc = torch.zeros((T, H, D), dtype=torch.float32, device=dev)

accumulate_interleaved_decode(q, cache, slots, lens, PAGE, scale, max_score, denom, acc, 0, 2)
out = acc / denom.unsqueeze(-1)

flat = cache.view(NB * PAGE, TOKEN_BYTES)
ref = torch.zeros_like(out)
for t in range(T):
    ids = slots[t, : lens[t].item()].long()
    rows = flat[ids]
    kv_fp8 = rows[:, :FP8_DIM].view(torch.float8_e4m3fn).float()
    sc = rows[:, 576:584].float()
    kv_fp8 = kv_fp8 * torch.pow(2.0, sc - 127.0).repeat_interleave(64, dim=-1)[:, :FP8_DIM]
    kv_rope = rows[:, FP8_DIM:FP8_DIM + 2 * ROPE_DIM].view(torch.bfloat16)[:, :ROPE_DIM].float()
    kv = torch.cat([kv_fp8, kv_rope], dim=-1)
    for h in range(H):
        s = (q[t, h].float() @ kv.T) * scale
        ref[t, h] = torch.softmax(s, dim=-1) @ kv

err = (out - ref).abs().max().item()
rel = err / ref.abs().max().item()
print(f"max_abs_err={err:.5f} rel={rel:.5f}")
print("PASS" if rel < 5e-2 else "FAIL")
