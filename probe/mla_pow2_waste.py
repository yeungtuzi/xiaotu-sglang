"""J387：量 `BLOCK_D = next_power_of_2(head_dim)` 造成的浪费。

现有稀疏 MLA kernel 里 `block_d = min(1024, next_power_of_2(head_dim))`，
而 ds41f 的 head_dim=576 ⇒ **BLOCK_D=1024**，每条 load/计算都跑 1024 个 lane
（其中 448 个是被 mask 掉的空转）。如果空转真的耗时，那么：
  head_dim=512（BLOCK_D=512）应该显著快于 head_dim=576（BLOCK_D=1024），
  且比值接近 1024/512 = 2×（或至少 1.78× = 1024/576）。

这个探针只改 D，不改 T/H/k，直接对比同一 kernel 的耗时。
"""
import time

import torch

import sys
sys.path.insert(0, "/h/shim")
sys.path.insert(0, "/h/sglang-qsa/python")

from vllm.v1.attention.backends.mla.sparse_mla_kernels import (
    accumulate_indexed_sparse_mla_attention_chunk as ref,
)


def run(D, T=2048, H=64, C=512, ROWS=100000, iters=5):
    dev = "musa:0"
    g = torch.Generator().manual_seed(0)
    q = torch.randn(T, H, D, generator=g, dtype=torch.float32).to(torch.bfloat16).to(dev)
    kv = torch.randn(ROWS, D, generator=g, dtype=torch.float32).to(torch.bfloat16).to(dev)
    lens = torch.full((T,), C, dtype=torch.int32, device=dev)
    idx = torch.randint(0, ROWS, (T, C), generator=g).to(torch.int32).to(dev)
    ms = torch.full((T, H), float("-inf"), dtype=torch.float32, device=dev)
    dn = torch.zeros((T, H), dtype=torch.float32, device=dev)
    ac = torch.zeros((T, H, D), dtype=torch.float32, device=dev)

    fn = lambda: ref(q, kv, idx, lens, 0.11, ms, dn, ac)
    for _ in range(2):
        fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.musa.synchronize()
    dt = (time.perf_counter() - t0) / iters * 1e3
    flop = 2 * T * H * C * D
    print(f"D={D:4d} BLOCK_D={1024 if D > 512 else 512:5d}  {dt:8.1f} ms  "
          f"{flop / (dt / 1e3) / 1e12:6.2f} TFLOPS", flush=True)
    return dt


def main():
    t512 = run(512)
    t576 = run(576)
    print(f"\n576/512 耗时比 = {t576 / t512:.2f}x  "
          f"(若 BLOCK_D 空转真耗时，应接近 2.0x；若完全不耗时，应接近 1.13x)",
          flush=True)


if __name__ == "__main__":
    main()
