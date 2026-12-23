"""QSA sparse_gqa_prefill 独立微基准：反推真实 topk + 扫 (BLOCK_N, warps, stages)。"""
import time

import torch

import sglang.srt.layers.attention.qsa.sparse_attn as SA

dev = "musa"
T, HQ, HKV, D = 15175, 24, 2, 128
q = (torch.randn(T, HQ, D, device=dev) * 0.1).to(torch.bfloat16)
k = (torch.randn(T, HKV, D, device=dev) * 0.1).to(torch.bfloat16)
v = (torch.randn(T, HKV, D, device=dev) * 0.1).to(torch.bfloat16)
cu = torch.tensor([0, T], device=dev, dtype=torch.int32)
scale = 1.0 / (D ** 0.5)


def make_idx(topk):
    idx = torch.randint(0, T, (T, HKV, topk), device=dev, dtype=torch.int32)
    idx.sort(dim=-1)
    return idx


def bench(topk, cfg, R=3):
    SA._MUSA_CONFIGS = [(float("inf"), cfg)]
    idx = make_idx(topk)
    fn = lambda: SA.sparse_gqa_fwd_interface_triton(q, k, v, T, idx, cu, scale)
    try:
        fn()
        torch.musa.synchronize()
    except Exception as ex:
        return None, f"{type(ex).__name__}: {str(ex)[:80]}"
    t0 = time.perf_counter()
    for _ in range(R):
        fn()
    torch.musa.synchronize()
    return (time.perf_counter() - t0) / R * 1e3, None


print("== 反推真实 topk（cfg=64,4,2 与当前服务一致）==", flush=True)
for topk in (256, 512, 1024, 2048, 4096):
    ms, err = bench(topk, (64, 4, 2))
    print(f"  topk={topk:5d}: " + (f"{ms:8.2f} ms" if ms else f"FAIL {err}"), flush=True)

print("\n== 扫配置（在 topk 上表中接近 116.8ms 的规模下）==", flush=True)
best = None
for topk in (1024, 2048):
    for cfg in ((64, 4, 2), (128, 4, 2), (128, 8, 3), (256, 8, 3), (64, 8, 3), (32, 4, 2), (256, 4, 2)):
        ms, err = bench(topk, cfg)
        tag = f"topk={topk} cfg={cfg}"
        if ms is None:
            print(f"  {tag}: FAIL {err}", flush=True)
            continue
        print(f"  {tag}: {ms:8.2f} ms", flush=True)
        if best is None or ms < best[0]:
            best = (ms, topk, cfg)
print(f"\n最优: {best}", flush=True)
