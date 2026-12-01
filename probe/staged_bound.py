"""Upper bound for 'packed residency + per-step fp8 staging'."""
import sys, time
sys.path.insert(0, "/h/probe")
import torch
import hot_expert_pool as hep

H, I, S, P = 5120, 2304, 6, 6
dev = torch.device("musa", 0); torch.musa.set_device(0)
packed13 = torch.randint(0, 256, (S, 2 * I, H // 2), dtype=torch.uint8, device=dev)
packed2 = torch.randint(0, 256, (S, H, I // 2), dtype=torch.uint8, device=dev)
scratch13 = torch.empty((P, 2 * I, H), dtype=torch.float8_e4m3fn, device=dev)
scratch2 = torch.empty((P, H, I), dtype=torch.float8_e4m3fn, device=dev)
lut = torch.empty(256 * 2, dtype=torch.uint8, device=dev)
s13 = torch.full((S, 2 * I, H // 32), 127, dtype=torch.uint8, device=dev)

def unpack(dst, src, N, K):
    n = N * K // 2
    hep._unpack_mxfp4_to_fp8_kernel[(P, (n + 511) // 512)](
        src.view(torch.uint16).reshape(S, -1), dst.view(torch.uint16).reshape(P, -1),
        lut, n, 512, num_warps=4)
    return dst

def wall(fn, iters=20):
    for _ in range(5): fn()
    torch.musa.synchronize(); t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.musa.synchronize(); return (time.perf_counter() - t0) / iters * 1e6

try:
    u1 = wall(lambda: unpack(scratch13, packed13, 2 * I, H))
    u2 = wall(lambda: unpack(scratch2, packed2, H, I))
    mb = P * (2 * I * H // 2 + H * I // 2) / 1e6
    print(f"unpack both shapes: {u1:.1f} + {u2:.1f} = {u1 + u2:.1f} us for {mb:.0f} MB packed"
          f" -> write {P*(2*I*H+H*I)/1e6:.0f} MB fp8", flush=True)
    print(f"estimated staged total = unpack {u1+u2:.0f} + fp8 gemv ~420 = {u1+u2+420:.0f} us"
          f"  [fp8 slots 420, packed inline 893]", flush=True)
except Exception as e:
    print("ERR", type(e).__name__, str(e)[:120])
