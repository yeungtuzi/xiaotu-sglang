"""J390：按**服务真实的 working set** 扫 MLA 的流水深度。

J389 的教训：probe 用 115 MB KV（进 L2）时是算力受限，拆 D 快 2.28×；
但服务 245 MB 装不进 L2，是随机 gather 延迟受限，拆 D 零收益。
所以任何调参都必须在**服务规模**下测：
  T=8192, k=512, KV rows=213504 (≈245 MB) —— 与服务一致。

这里扫 (num_stages, 有/无分支)，看延迟受限下有没有更好的配置。
"""
import sys
import time

import torch

sys.path.insert(0, "/h/shim")
sys.path.insert(0, "/h/sglang-qsa/python")

from vllm.v1.attention.backends.mla.sparse_mla_kernels import (
    accumulate_indexed_sparse_mla_attention_chunk as ref,
)

TUNE = "/h/probe/mla_tune"


def set_tune(cfg: str):
    with open(TUNE, "w") as f:
        f.write(cfg + "\n")


def bench(q, kv, idx, lens, ms, dn, ac, iters=3):
    fn = lambda: ref(q, kv, idx, lens, 0.11, ms, dn, ac)
    fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.musa.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3


def main():
    dev = "musa:0"
    import os
    T, H, D, C, ROWS = 8192, 64, int(os.environ.get("D_DIM", "512")), int(os.environ.get("C_CAND", "128")), 213504
    g = torch.Generator().manual_seed(0)
    q = torch.randn(T, H, D, generator=g, dtype=torch.float32).to(torch.bfloat16).to(dev)
    # J392：可选的"跨步视图"测试 —— 服务里 kv_flat 是 paged cache 的视图，
    # stride(0) 可能不是 D（每槽 576 B 布局）。这里用 [ROWS, PAD] 再切 [:, :D] 复现。
    _PAD = int(os.environ.get("KV_STRIDE", "0")) or D
    _kv_full = torch.randn(ROWS, _PAD, generator=g, dtype=torch.float32).to(torch.bfloat16).to(dev)
    kv = _kv_full[:, :D] if _PAD != D else _kv_full
    print(f"kv stride(0)={kv.stride(0)} stride(1)={kv.stride(1)} contiguous={kv.is_contiguous()}",
          flush=True)
    idx = torch.randint(0, ROWS, (T, C), generator=g).to(torch.int32).to(dev)
    import os
    _KL = int(os.environ.get("K_LEN", "512"))     # J390：服务里 lens 可能远小于 512
    lens = torch.full((T,), min(_KL, C), dtype=torch.int32, device=dev)
    ms = torch.full((T, H), float("-inf"), dtype=torch.float32, device=dev)
    dn = torch.zeros((T, H), dtype=torch.float32, device=dev)
    ac = torch.zeros((T, H, D), dtype=torch.float32, device=dev)
    print(f"working set: KV={ROWS * D * 2 / 2**20:.0f} MiB  T={T} C={C} k_len={int(lens[0])}", flush=True)

    for cfg, desc in (
        ("4 2 0 0", "旧 kernel BLOCK_D=1024"),
        ("4 2 1 0", "split D（有分支）"),
        ("4 3 1 0", "split D stages=3"),
        ("4 4 1 0", "split D stages=4"),
        ("4 4 1 1", "split D stages=4 无分支"),
        ("8 4 1 0", "split D hb=8 stages=4"),
    ):
        set_tune(cfg)
        try:
            ms_ = bench(q, kv, idx, lens, ms, dn, ac)
            print(f"tune={cfg:9s} {desc:26s} {ms_:8.1f} ms", flush=True)
        except Exception as e:
            print(f"tune={cfg:9s} {desc:26s} FAIL {type(e).__name__}: {str(e)[:60]}", flush=True)
    set_tune("4 2 0 0")


if __name__ == "__main__":
    main()
