"""不同 T 下 moe_prefill 的耗时（含 BM 影响）。"""
import time

import torch

import sglang.kernels.ops.moe.qfnmx_moe_prefill as m

dev = "musa"
E, H, I = 512, 2560, 320
torch.manual_seed(0)
w13 = torch.randint(0, 256, (E, 2 * I, H // 2), device=dev, dtype=torch.uint8)
s13 = torch.full((E, 2 * I, H // 32), 127, device=dev, dtype=torch.uint8)
w2 = torch.randint(0, 256, (E, H, I // 2), device=dev, dtype=torch.uint8)
s2 = torch.full((E, H, I // 32), 127, device=dev, dtype=torch.uint8)

for T in (1000, 4000, 13487):
    x = (torch.randn(T, H, device=dev) * 0.1).to(torch.bfloat16)
    ids = torch.randint(0, E, (T, 10), device=dev, dtype=torch.int32)
    wts = torch.softmax(torch.randn(T, 10, device=dev), -1).float()
    for bm in (64, 128):
        m.BM = bm
        try:
            m.moe_prefill(x, wts, ids, w13, s13, w2, s2, E)
            torch.musa.synchronize()
            for _ in range(1):
                m.moe_prefill(x, wts, ids, w13, s13, w2, s2, E)
            torch.musa.synchronize()
            t0 = time.perf_counter()
            R = 3
            for _ in range(R):
                m.moe_prefill(x, wts, ids, w13, s13, w2, s2, E)
            torch.musa.synchronize()
            ms = (time.perf_counter() - t0) / R * 1e3
            print(f"  T={T:6d} BM={bm:3d}: {ms:8.2f} ms  -> 48 层 {ms*48/1000:.0f} ms", flush=True)
        except Exception as ex:
            print(f"  T={T:6d} BM={bm:3d}: FAIL {type(ex).__name__}: {str(ex)[:70]}", flush=True)
