"""对拍：向量化 store_v4 vs 逐 token 循环（同一地址算术，必须逐字节相同）+ 计时。"""
import sys, time
sys.path.insert(0, "/h/sglang-qsa/python")
import torch
from sglang.kernels.ops.kvcache.qfnmx_store_v4 import store_v4, NOPE_DIM, ROPE_DIM, TOKEN_BYTES, TOKEN_STRIDE, SCALE_DIM

dev = "musa:0"
torch.manual_seed(0)
PAGE, NB, T = 256, 6, 700
cache = torch.zeros(NB, PAGE, 1, TOKEN_STRIDE, dtype=torch.uint8, device=dev)
ref = cache.clone()
x = (torch.randn(T, 512, device=dev) * 2).to(torch.bfloat16)
idx = torch.randperm(NB * PAGE, device=dev)[:T].to(torch.int32)

store_v4(x, cache, idx, PAGE)

# 参考实现：逐 token 循环（与旧版完全一致）
flat = ref.reshape(-1)
xf = x.float()
nope, rope = xf[:, :NOPE_DIM], x[:, NOPE_DIM:].contiguous()
blocks = nope.view(T, NOPE_DIM // 64, 64)
amax = blocks.abs().amax(dim=-1)
exp = torch.where(amax > 0, torch.ceil(torch.log2(amax / 448.0)), torch.full_like(amax, -127.0)).clamp(-127, 127)
scale = torch.exp2(exp)
q = (blocks / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
qb = q.view(torch.uint8).view(T, NOPE_DIM)
sb = (exp + 127).to(torch.uint8)
bs = ref.stride(0)
for t in range(T):
    base = int(idx[t]) // PAGE * bs + int(idx[t]) % PAGE * TOKEN_STRIDE
    flat[base:base + NOPE_DIM] = qb[t]
    flat[base + NOPE_DIM:base + TOKEN_BYTES] = rope[t].view(torch.uint8)
    flat[base + TOKEN_BYTES:base + TOKEN_BYTES + 7] = sb[t]
    flat[base + TOKEN_BYTES + 7] = 127

same = (cache.view(torch.int16).long() == ref.view(torch.int16).long()).all().item()
print("逐字节相同:", same, "PASS" if same else "FAIL")

for name, fn in (("vector", lambda: store_v4(x, cache, idx, PAGE)),):
    fn(); torch.musa.synchronize(); t0 = time.perf_counter()
    for _ in range(5):
        fn()
    torch.musa.synchronize()
    print(f"{name}: {(time.perf_counter()-t0)/5*1000:.2f} ms / {T} tokens")
