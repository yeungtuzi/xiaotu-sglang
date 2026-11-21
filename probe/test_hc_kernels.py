"""独立验证 hyperconnection 融合 kernel 的正确性与耗时。"""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

dev = "musa"
HC, HS = 4, 2560


@triton.jit
def mix_tail(M, H, OUT, hs, hc: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    blk = tl.program_id(1)
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < hs
    acc = tl.zeros((BLOCK,), tl.float32)
    for g in tl.static_range(hc):
        idx = row * (hc * hs) + g * hs + offs
        m = tl.load(M + idx, mask=mask, other=0.0).to(tl.float32)
        h = tl.load(H + idx, mask=mask, other=0.0).to(tl.float32)
        acc += tl.sigmoid(m) * h
    tl.store(OUT + row * hs + offs, (acc / hc).to(OUT.dtype.element_ty), mask=mask)


@triton.jit
def combine(RES, BO, BW, OUT, hs, hc: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    blk = tl.program_id(1)
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < hs
    bo = tl.load(BO + row * hs + offs, mask=mask, other=0.0).to(tl.float32)
    for g in tl.static_range(hc):
        idx = row * (hc * hs) + g * hs + offs
        r = tl.load(RES + idx, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(BW + row * hc + g).to(tl.float32)
        tl.store(OUT + idx, (r + bo * w).to(OUT.dtype.element_ty), mask=mask)


rows = 1
m = torch.randn(rows, HC * HS, device=dev, dtype=torch.bfloat16)
h = torch.randn(rows, HC * HS, device=dev, dtype=torch.bfloat16)
res = torch.randn(rows, HC * HS, device=dev, dtype=torch.bfloat16)
bo = torch.randn(rows, HS, device=dev, dtype=torch.bfloat16)
bw = torch.randn(rows, HC, device=dev, dtype=torch.bfloat16)

# eager refs
r_mix = (torch.sigmoid(m).unflatten(-1, (HC, HS)) * h.unflatten(-1, (HC, HS))).mean(dim=-2)
r_comb = (res.unflatten(-1, (HC, HS)) + bo.unsqueeze(-2) * bw.unsqueeze(-1)).flatten(-2)

out_mix = torch.empty((rows, HS), device=dev, dtype=torch.bfloat16)
mix_tail[(rows, (HS + 1023) // 1024)](m, h, out_mix, HS, HC, BLOCK=1024)
out_comb = torch.empty_like(res)
combine[(rows, (HS + 1023) // 1024)](res, bo, bw, out_comb, HS, HC, BLOCK=1024)
print("mix max_err:", (out_mix.float() - r_mix.float()).abs().max().item())
print("comb max_err:", (out_comb.float() - r_comb.float()).abs().max().item())


def bench(name, fn, n=200):
    for _ in range(20):
        fn()
    torch.musa.synchronize()
    import time

    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    t1 = time.perf_counter()
    torch.musa.synchronize()
    print(f"{name:28s} cpu={(t1-t0)/n*1e6:7.1f}us", flush=True)


def eager_mix():
    return (torch.sigmoid(m).unflatten(-1, (HC, HS)) * h.unflatten(-1, (HC, HS))).mean(dim=-2)


def triton_mix():
    o = torch.empty((rows, HS), device=dev, dtype=torch.bfloat16)
    mix_tail[(rows, (HS + 1023) // 1024)](m, h, o, HS, HC, BLOCK=1024)
    return o


bench("eager mix tail", eager_mix)
bench("triton mix tail", triton_mix)
