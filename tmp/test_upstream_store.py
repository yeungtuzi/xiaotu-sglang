import sys
sys.path.insert(0, "/h/sglang-qsa/python")
import torch
from sglang.kernels.ops.kvcache.triton_store_cache import triton_fused_store_flashmla

dev = "musa:0"
torch.manual_seed(0)
PAGE, NB, T = 256, 8, 300
SLOT = 576
BPB = PAGE * SLOT + PAGE * 8 + PAGE   # 149760 与实测一致
cache = torch.zeros(NB, BPB, dtype=torch.uint8, device=dev)
x = (torch.randn(T, 512, device=dev) * 2).to(torch.bfloat16)
idx = torch.randint(0, NB * PAGE, (T,), dtype=torch.int32, device=dev)

triton_fused_store_flashmla(x, cache, idx, PAGE)
torch.musa.synchronize()

# 参考：block = [PAGE*576 数据][PAGE*8 scale][PAGE 填充]
ref = torch.zeros_like(cache)
flat = ref.reshape(-1)
xf = x.float()
nope, rope = xf[:, :448], x[:, 448:]
blk = nope.view(T, 7, 64)
amax = blk.abs().amax(dim=-1)
exp = torch.where(amax > 0, torch.ceil(torch.log2(amax / 448.0)), torch.full_like(amax, -127.0)).clamp(-127, 127)
sc = torch.exp2(exp)
q = (blk / sc.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).view(T, 448)
sb = (exp + 127).to(torch.uint8)
for t in range(T):
    i = int(idx[t]); b = i // PAGE; p = i % PAGE
    base = b * BPB
    flat[base + p * SLOT : base + p * SLOT + 448] = q[t]
    flat[base + p * SLOT + 448 : base + p * SLOT + SLOT] = rope[t].view(torch.uint8)
    flat[base + PAGE * SLOT + p * 8 : base + PAGE * SLOT + p * 8 + 7] = sb[t]
    flat[base + PAGE * SLOT + p * 8 + 7] = 127

nz = (cache != 0).sum().item()
print("upstream 写入的非零字节数:", nz)
same = (cache.view(torch.int16).long() == ref.view(torch.int16).long()).all().item()
print("与参考(blk-split)逐字节相同:", same)
# 若不同，看看 upstream 实际写在哪
pos = (cache != 0).nonzero()[:5]
print("upstream 前几个非零位置:", pos.tolist())
print("参考前几个非零位置:", (ref != 0).nonzero()[:5].tolist())
