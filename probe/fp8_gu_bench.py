import sys, time
sys.path.insert(0, "/h/probe")
import torch
import hot_expert_pool as hep

H, I, S, P = 5120, 2304, 6, 6
dev = torch.device("musa", 0); torch.musa.set_device(0)
w13 = torch.randint(0, 256, (S, 2 * I, H), dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
s13 = torch.full((S, 2 * I, H // 32), 127, dtype=torch.uint8, device=dev)
x = torch.randn(P, H, dtype=torch.bfloat16, device=dev)
tok = torch.arange(P, dtype=torch.int32, device=dev)
slot = torch.arange(P, dtype=torch.int32, device=dev)
act = torch.empty(P, I, dtype=torch.bfloat16, device=dev)

def wall(fn, iters=30):
    for _ in range(5): fn()
    torch.musa.synchronize(); t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.musa.synchronize(); return (time.perf_counter() - t0) / iters * 1e6

mb = P * 2 * I * H / 1e6
for name, kern, BN, BK, NG in (("v2", hep._fp8_blk32_gu_v2_kernel, 16, 128, 4),
                               ("v3", hep._fp8_blk32_gu_v3_kernel, 16, 128, 4),
                               ("v3", hep._fp8_blk32_gu_v3_kernel, 16, 64, 2),
                               ("v3", hep._fp8_blk32_gu_v3_kernel, 32, 64, 2),
                               ("v3", hep._fp8_blk32_gu_v3_kernel, 8, 256, 8)):
    for warps in (4, 8):
        try:
            act.zero_()
            kern[(P, (I + BN - 1) // BN)](x, w13, s13, tok, slot, act, H, I, 10.0, BN, BK, NG,
                                          num_warps=warps)
            torch.musa.synchronize()
            ref = act.float().cpu().clone()
            us = wall(lambda: kern[(P, (I + BN - 1) // BN)](x, w13, s13, tok, slot, act, H, I,
                                                            10.0, BN, BK, NG, num_warps=warps))
            print(f"{name} BN={BN:>2} BK={BK:>3} w={warps}: {us:7.1f} us  {mb/us*1e3:5.0f} GB/s", flush=True)
            if name == "v2":
                globals()["REF"] = ref
            else:
                r = globals().get("REF")
                if r is not None:
                    d = ((ref - r).abs() / (r.abs().max() + 1e-9)).max().item()
                    print(f"    vs v2 rel_max={d:.2e}", "OK" if d < 5e-3 else "DIFF", flush=True)
        except Exception as e:
            print(f"{name} BN={BN} BK={BK} w={warps}: ERR {str(e)[:60]}", flush=True)
