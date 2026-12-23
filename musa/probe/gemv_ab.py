"""A/B：同一内核结构（按字节加载 + 两次归约，无 dot/trans），只比较解码方式。
   A = 16 项 LUT 查表；B = 纯算术。"""
import time, torch, triton, triton.language as tl
d = "musa:0"

@triton.jit
def _gemv_lut(p_ptr, s_ptr, vt_ptr, x_ptr, e_ptr, o_ptr,
              K: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, MB: tl.constexpr):
    slot = tl.program_id(0); nb = tl.program_id(1)
    e = tl.load(e_ptr + slot).to(tl.int64)
    rn = nb * BM + tl.arange(0, BM)
    acc = tl.zeros((BM,), dtype=tl.float32)
    pbase = e * N * (K // 2) + rn * (K // 2)
    sbase = e * N * (K // 32) + rn * (K // 32)
    xb = x_ptr + slot * K
    for k0 in range(0, K // 2, MB):
        rb = k0 + tl.arange(0, MB)
        b = tl.load(p_ptr + pbase[:, None] + rb[None, :]).to(tl.int32)
        sc = tl.load(s_ptr + sbase[:, None] + (rb // 16)[None, :]).to(tl.int32)
        mul = tl.exp2((sc - 127).to(tl.float32))
        lo = tl.load(vt_ptr + (b & 0xF)) * mul
        hi = tl.load(vt_ptr + ((b >> 4) & 0xF)) * mul
        xe = tl.load(xb + 2 * rb).to(tl.float32)
        xo = tl.load(xb + 2 * rb + 1).to(tl.float32)
        acc += tl.sum(lo * xe[None, :] + hi * xo[None, :], axis=1)
    tl.store(o_ptr + slot * N + rn, acc.to(tl.bfloat16))

@triton.jit
def _gemv_arith(p_ptr, s_ptr, x_ptr, e_ptr, o_ptr,
                K: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, MB: tl.constexpr):
    slot = tl.program_id(0); nb = tl.program_id(1)
    e = tl.load(e_ptr + slot).to(tl.int64)
    rn = nb * BM + tl.arange(0, BM)
    acc = tl.zeros((BM,), dtype=tl.float32)
    pbase = e * N * (K // 2) + rn * (K // 2)
    sbase = e * N * (K // 32) + rn * (K // 32)
    xb = x_ptr + slot * K
    for k0 in range(0, K // 2, MB):
        rb = k0 + tl.arange(0, MB)
        b = tl.load(p_ptr + pbase[:, None] + rb[None, :]).to(tl.int32)
        sc = tl.load(s_ptr + sbase[:, None] + (rb // 16)[None, :]).to(tl.int32)
        kk = (sc - 127).to(tl.float32)
        mul = tl.exp2(kk)
        n0 = b & 0xF
        n1 = (b >> 4) & 0xF
        e0 = (n0 >> 1) & 3
        e1 = (n1 >> 1) & 3
        m0 = n0 & 1
        m1 = n1 & 1
        a0 = tl.where(e0 == 0, 0.5 * m0, (1.0 + 0.5 * m0) * tl.exp2((e0 - 1).to(tl.float32)))
        a1 = tl.where(e1 == 0, 0.5 * m1, (1.0 + 0.5 * m1) * tl.exp2((e1 - 1).to(tl.float32)))
        lo = tl.where(((n0 >> 3) & 1) == 1, -a0, a0) * mul
        hi = tl.where(((n1 >> 3) & 1) == 1, -a1, a1) * mul
        xe = tl.load(xb + 2 * rb).to(tl.float32)
        xo = tl.load(xb + 2 * rb + 1).to(tl.float32)
        acc += tl.sum(lo * xe[None, :] + hi * xo[None, :], axis=1)
    tl.store(o_ptr + slot * N + rn, acc.to(tl.bfloat16))

VT = torch.tensor([0., .5, 1, 1.5, 2, 3, 4, 6, 0., -.5, -1, -1.5, -2, -3, -4, -6], device=d)

def run(kind, pk, sc, xs, ei, N, K, BM, MB):
    o = torch.empty((xs.shape[0], N), dtype=torch.bfloat16, device=pk.device)
    grid = (xs.shape[0], triton.cdiv(N, BM))
    if kind == "lut":
        _gemv_lut[grid](pk, sc, VT, xs, ei, o, K, N, BM, MB, num_warps=4)
    else:
        _gemv_arith[grid](pk, sc, xs, ei, o, K, N, BM, MB, num_warps=4)
    return o

if __name__ == "__main__":
    torch.manual_seed(0)
    E, K, N, S = 512, 2560, 1280, 10
    pk = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device=d)
    sc = torch.randint(119, 123, (E, N, K // 32), dtype=torch.uint8, device=d)
    xs = torch.randn(S, K, device=d, dtype=torch.bfloat16)
    ei = torch.randint(0, E, (S,), dtype=torch.int64, device=d)
    for BM in (8, 16, 32):
        for MB in (128, 256):
            line = f"BM={BM:3d} MB={MB:4d}: "
            for kind in ("lut", "arith"):
                try:
                    run(kind, pk, sc, xs, ei, N, K, BM, MB); torch.musa.synchronize()
                    t0 = time.perf_counter()
                    for _ in range(3): run(kind, pk, sc, xs, ei, N, K, BM, MB)
                    torch.musa.synchronize()
                    us = (time.perf_counter() - t0) / 3 * 1e6
                    line += f"{kind}={us:7.1f}us ({S*N*K*0.5/us/1e3:5.1f} GB/s)  "
                except Exception as ex:
                    line += f"{kind}=FAIL({str(ex)[:28]})  "
            print(line, flush=True)
