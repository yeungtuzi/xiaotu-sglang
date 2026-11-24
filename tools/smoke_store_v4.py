"""对拍：store_v4 的两种布局 × 两种写入方式，各自与独立参考实现比较 + 计时。

用法（在容器内）：
    QFNMX_STORE_LAYOUT=block|legacy  QFNMX_STORE_V4_VECTOR=0|1  python3.10 smoke_store_v4.py

参考实现刻意"用最笨的办法"逐字节手写，不复用 store_v4 的地址算术，否则对拍没有意义。
"""
import os
import sys
import time

sys.path.insert(0, "/h/sglang-qsa/python")
import torch
from sglang.kernels.ops.kvcache.qfnmx_store_v4 import (
    NOPE_DIM,
    ROPE_DIM,
    SCALE_DIM,
    TOKEN_BYTES,
    store_v4,
)

dev = "musa:0"
torch.manual_seed(0)
PAGE, NB, T = 256, 6, 700
BPB = PAGE * TOKEN_BYTES + PAGE * SCALE_DIM + PAGE   # 149760，与真实 cache 一致
LAYOUT = os.environ.get("QFNMX_STORE_LAYOUT", "legacy")

cache = torch.zeros(NB, BPB, dtype=torch.uint8, device=dev)
ref = cache.clone()
x = (torch.randn(T, 512, device=dev) * 2).to(torch.bfloat16)
idx = torch.randperm(NB * PAGE, device=dev)[:T].to(torch.int32)

store_v4(x, cache, idx, PAGE)

# ---- 独立参考实现：逐 token 手写 ----
flat = ref.reshape(-1)
xf = x.float()
nope, rope = xf[:, :NOPE_DIM], x[:, NOPE_DIM:].contiguous()
blocks = nope.view(T, NOPE_DIM // 64, 64)
amax = blocks.abs().amax(dim=-1)
exp = torch.where(
    amax > 0, torch.ceil(torch.log2(amax / 448.0)), torch.full_like(amax, -127.0)
).clamp(-127, 127)
scale = torch.exp2(exp)
q = (blocks / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
qb = q.view(torch.uint8).view(T, NOPE_DIM)
sb = (exp + 127).to(torch.uint8)
bs = ref.stride(0)
for t in range(T):
    slot = int(idx[t])
    bb = slot // PAGE * bs
    p = slot % PAGE
    base = bb + p * TOKEN_BYTES
    flat[base : base + NOPE_DIM] = qb[t]
    flat[base + NOPE_DIM : base + TOKEN_BYTES] = rope[t].view(torch.uint8)
    if LAYOUT == "block":
        s_off = bb + PAGE * TOKEN_BYTES + p * SCALE_DIM      # 块尾 scale 区
    else:
        s_off = base + TOKEN_BYTES                            # 紧跟 token 数据
    flat[s_off : s_off + 7] = sb[t]
    flat[s_off + 7] = 127

same = (cache.view(torch.int16).long() == ref.view(torch.int16).long()).all().item()
print(f"layout={LAYOUT} vector={os.environ.get('QFNMX_STORE_V4_VECTOR','0')} "
      f"逐字节相同: {same} {'PASS' if same else 'FAIL'}")

torch.musa.synchronize()
t0 = time.perf_counter()
for _ in range(5):
    store_v4(x, cache, idx, PAGE)
torch.musa.synchronize()
print(f"耗时: {(time.perf_counter() - t0) / 5 * 1000:.2f} ms / {T} tokens")