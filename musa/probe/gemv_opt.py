"""在 LUT 版本上继续优化：scale 按组加载（减寄存器）、uint8 保持、扫描 (BM, MB, warps)。"""
import time, torch, triton, triton.language as tl
d = "musa:0"

@triton.jit
def _k(p_ptr, s_ptr, vt_ptr, x_ptr, e_ptr, o_ptr,
       K: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, MB: tl.constexpr):
    slot = tl.program_id(0); nb = tl.program_id(1)
    e = tl.load(e_ptr + slot).to(tl.int64)
    rn = nb * BM + tl.arange(0, BM)
    acc = tl.zeros((BM,), dtype=tl.float32)
    pbase = e * N * (K // 2) + rn * (K // 2)
    sbase = e * N * (K // 32) + rn * (K // 32)
    xb = x_ptr + slot * K
    NG: tl.constexpr = MB // 16                      # 每块内的 scale 组数
    for k0 in range(0, K // 2, MB):
        rb = k0 + tl.arange(0, MB)
        b = tl.load(p_ptr + pbase[:, None] + rb[None, :])
        sg = tl.load(s_ptr + sbase[:, None] + (k0 // 16 + tl.arange(0, NG))[None, :]).to(tl.int32)
        mul_g = tl.exp2((sg - 127).to(tl.float32))                       # [BM, NG]
        mul = tl.reshape(tl.broadcast_to(mul_g[:, :, None], (BM, NG, 16)), (BM, MB))
        bi = b.to(tl.int32)
        lo = tl.load(vt_ptr + (bi & 0xF)) * mul
        hi = tl.load(vt_ptr + ((bi >> 4) & 0xF)) * mul
        xe = tl.load(xb + 2 * rb).to(tl.float32)
        xo = tl.load(xb + 2 * rb + 1).to(tl.float32)
        acc += tl.sum(lo * xe[None, :] + hi * xo[None, :], axis=1)
    tl.store(o_ptr + slot * N + rn, acc.to(tl.bfloat16))

VT = torch.tensor([0., .5, 1, 1.5, 2, 3, 4, 6, 0., -.5, -1, -1.5, -2, -3, -4, -6], device=d)

def run(pk, sc, xs, ei, N, K, BM, MB, nw):
    o = torch.empty((xs.shape[0], N), dtype=torch.bfloat16, device=pk.device)
    _k[(xs.shape[0], triton.cdiv(N, BM))](pk, sc, VT, xs, ei, o, K, N, BM, MB, num_warps=nw)
    return o

if __name__ == "__main__":
    torch.manual_seed(0)
    E, K, N, S = 512, 2560, 1280, 10
    pk = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device=d)
    sc = torch.randint(119, 123, (E, N, K // 32), dtype=torch.uint8, device=d)
    xs = torch.randn(S, K, device=d, dtype=torch.bfloat16)
    ei = torch.randint(0, E, (S,), dtype=torch.int64, device=d)
    # 正确性
    got = run(pk, sc, xs, ei, N, K, 16, 128, 4); torch.musa.synchronize()
    nibv = VT
    nib = torch.stack([(pk & 0xF).long(), (pk >> 4).long()], -1).reshape(E, N, K)
    deq = nibv[nib] * torch.exp2(sc.float().reshape(E, N, K // 32) - 127.0).repeat_interleave(32, -1)
    want = torch.stack([deq[ei[i]].float() @ xs[i].float() for i in range(S)])
    print("相对误差:", float(((got.float() - want).abs().mean() / want.abs().mean())), flush=True)
    best = None
    for BM in (8, 16, 32):
        for MB in (32, 64, 128, 256):
            for nw in (2, 4, 8):
                try:
                    run(pk, sc, xs, ei, N, K, BM, MB, nw); torch.musa.synchronize()
                    t0 = time.perf_counter()
                    for _ in range(3): run(pk, sc, xs, ei, N, K, BM, MB, nw)
                    torch.musa.synchronize()
                    us = (time.perf_counter() - t0) / 3 * 1e6
                    bw = S * N * K * 0.5 / us / 1e3
                    if best is None or us < best[0]: best = (us, BM, MB, nw, bw)
                except Exception:
                    pass
    print(f"最佳: {best[0]:.1f} us/层  BM={best[1]} MB={best[2]} warps={best[3]}  带宽={best[4]:.1f} GB/s", flush=True)
