"""最小复现：V4 布局 KV 写入在长上下文索引下是否越界/踩坏。

两种用法：
  python probe_store_long.py <T> <n_slots> [page_size]
模拟 `set_swa_key_buffer_radix_fused_n` 的写入：normed[T,512] → paged cache（block 布局）。
"""
import sys, time
import torch

from sglang.kernels.ops.kvcache.qfnmx_store_v4 import store_v4

T = int(sys.argv[1]) if len(sys.argv) > 1 else 8192
N_SLOTS = int(sys.argv[2]) if len(sys.argv) > 2 else 213248
PAGE = int(sys.argv[3]) if len(sys.argv) > 3 else 256
dev = "musa"

TOKEN_BYTES = 576
SCALE_BYTES = 8
n_blocks = (N_SLOTS + PAGE - 1) // PAGE
block_stride = PAGE * TOKEN_BYTES + PAGE * SCALE_BYTES + PAGE
cache = torch.zeros((n_blocks, block_stride), dtype=torch.uint8, device=dev)
print(f"T={T} slots={N_SLOTS} page={PAGE} blocks={n_blocks} stride={block_stride} "
      f"cache={cache.numel()/2**20:.1f} MiB", flush=True)

normed = (torch.randn(T, 512, dtype=torch.bfloat16, device=dev) * 0.1)
idx = torch.randint(0, N_SLOTS, (T,), dtype=torch.int32, device=dev)

t0 = time.perf_counter()
store_v4(normed, cache, idx, PAGE)
torch.musa.synchronize()
dt = (time.perf_counter() - t0) * 1000
# 回读校验：抽 8 个 token，检查数据区确实被写入（非全 0）
sample = idx[:8].to(torch.int64)
ok = 0
for s in sample.tolist():
    b = (s // PAGE) * block_stride + (s % PAGE) * TOKEN_BYTES
    if bool((cache.view(-1)[b:b + 64] != 0).any()):
        ok += 1
print(f"store_v4 ok: {dt:.1f} ms, sample_written={ok}/8", flush=True)
