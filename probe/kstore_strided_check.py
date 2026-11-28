"""验证假设：`k_norm_rope_store` 假设 `kv` 是**连续**的；若传进来的是 strided 视图
（例如 fused qkv 里 `qkv[..., :512]`），内核用 `off*D` 扁平寻址就会读飞 ⇒ illegal memory access。

服务里 D=512、T=8192、`[who] store idx max=8447 << 213504 槽`（不越界），
所以融合内核崩掉的原因不可能是 out_loc —— 这个假设是当前最合理的解释。
"""
import os
import sys

import torch

NOPE, ROPE, TOKEN_BYTES, SCALE_DIM = 448, 64, 576, 8


def build(T, D, page_size, nblocks, strided, dev="musa", seed=7):
    g = torch.Generator().manual_seed(seed)
    if strided:
        big = torch.randn(T, D * 2, generator=g).to(torch.bfloat16).to(dev)
        kv = big[:, :D]                     # stride = (2D, 1)，非连续
        assert not kv.is_contiguous()
    else:
        kv = torch.randn(T, D, generator=g).to(torch.bfloat16).to(dev)
    weight = torch.randn(D, generator=g).abs().to(torch.bfloat16).to(dev)
    fr = torch.zeros(16384, ROPE // 2, dtype=torch.complex64, device=dev)
    ang = torch.rand(16384, ROPE // 2, generator=g).to(dev) * 6.28
    fr.real = torch.cos(ang); fr.imag = torch.sin(ang)
    positions = torch.arange(T, device=dev, dtype=torch.int64)
    out_loc = torch.arange(T, device=dev, dtype=torch.int64) + 256
    block_stride = ((page_size * (TOKEN_BYTES + SCALE_DIM) + 575) // 576) * 576
    cache = torch.zeros(nblocks, block_stride, dtype=torch.uint8, device=dev)
    return kv, weight, fr, positions, out_loc, cache, block_base_ref(out_loc, page_size, block_stride), block_stride


def block_base_ref(out_loc, page_size, block_stride):
    return (out_loc // page_size) * block_stride + (out_loc % page_size) * TOKEN_BYTES


def main():
    from sglang.kernels.ops.kvcache.qfnmx_kstore_fused import k_norm_rope_store
    os.environ["XTS_STORE_LAYOUT"] = "block"
    T, D, page, nb = 8192, 512, 256, 834
    for strided in (False, True):
        torch.musa.empty_cache()
        kv, w, fr, pos, ol, cache, db, bs = build(T, D, page, nb, strided)
        # 参考：把同样的 kv 用 torch 路径写到另一块 cache，逐字节对比
        c2 = torch.zeros_like(cache)
        try:
            k_norm_rope_store(kv, w, 1e-6, fr, pos, cache, ol, page)
            torch.musa.synchronize()
            print(f"[{'strided' if strided else 'contig '}] 内核 ok", flush=True)
        except Exception as e:
            print(f"[{'strided' if strided else 'contig '}] 内核异常: {type(e).__name__}: {str(e)[:120]}", flush=True)
            return
        # 用连续副本再跑一次，比较字节（若内核忽略 stride，两者会不同）
        kvc = kv.contiguous()
        k_norm_rope_store(kvc, w, 1e-6, fr, pos, c2, ol, page)
        torch.musa.synchronize()
        a, b = cache.reshape(-1), c2.reshape(-1)
        nd = int((a != b).sum())
        print(f"[{'strided' if strided else 'contig '}] 与连续副本的差异字节 = {nd}", flush=True)


if __name__ == "__main__":
    main()
