"""decode 全 fp8 融合 GEMV v3：算术解码（无 gather）→ fp8 → tl.dot fp8 张量核。
   零主机同步、零全局缓冲。"""
import time, torch, triton, triton.language as tl
d = "musa:0"

@triton.jit
def _dec(nib, kk):
    """e2m1 半字节 + e8m0 指数 → fp8 值（算术，无查表）。"""
    sign = (nib >> 3) & 1
    e = (nib >> 1) & 3
    m = nib & 1
    mag = tl.where(e == 0, 0.5 * m, (1.0 + 0.5 * m) * tl.exp2((e - 1).to(tl.float32)))
    return tl.where(sign == 1, -mag, mag) * tl.exp2(kk)

@triton.jit
def _gemv(p_ptr, s_ptr, x_ptr, e_ptr, o_ptr,
          K: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, MB: tl.constexpr):
    slot = tl.program_id(0)
    nb = tl.program_id(1)
    e = tl.load(e_ptr + slot).to(tl.int64)
    rn = nb * BM + tl.arange(0, BM)
    acc = tl.zeros((16, BM), dtype=tl.float32)
    pbase = e * N * (K // 2) + rn * (K // 2)
    sbase = e * N * (K // 32) + rn * (K // 32)
    xb = x_ptr + slot * K
    for k0 in range(0, K // 2, MB):
        rb = k0 + tl.arange(0, MB)
        b = tl.load(p_ptr + pbase[:, None] + rb[None, :]).to(tl.int32)
        sc = tl.load(s_ptr + sbase[:, None] + (rb // 16)[None, :]).to(tl.int32)
        kk = (sc - 127).to(tl.float32)
        lo = _dec(b & 0xF, kk).to(tl.float8e4nv)
        hi = _dec((b >> 4) & 0xF, kk).to(tl.float8e4nv)
        a_lo = tl.load(xb + 2 * rb).to(tl.float8e4nv)
        a_hi = tl.load(xb + 2 * rb + 1).to(tl.float8e4nv)
        alo = tl.broadcast_to(a_lo[None, :], (16, MB))
        ahi = tl.broadcast_to(a_hi[None, :], (16, MB))
        acc += tl.dot(alo, tl.trans(lo), out_dtype=tl.float32)
        acc += tl.dot(ahi, tl.trans(hi), out_dtype=tl.float32)
    tl.store(o_ptr + slot * N + rn, tl.max(acc, axis=0).to(tl.bfloat16))


def gemv(packed, scales, x8slots, eidx, N, K, BM=64, MB=128):
    o = torch.empty((x8slots.shape[0], N), dtype=torch.bfloat16, device=packed.device)
    _gemv[(x8slots.shape[0], triton.cdiv(N, BM))](packed, scales, x8slots, eidx, o, K, N, BM, MB, num_warps=4)
    return o


if __name__ == "__main__":
    torch.manual_seed(0)
    E, K, N, S = 8, 2560, 1280, 10
    pk = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device=d)
    sc = torch.randint(119, 123, (E, N, K // 32), dtype=torch.uint8, device=d)
    x = torch.randn(S, K, device=d, dtype=torch.bfloat16)
    sxs = (x.abs().max() / 448.0).clamp_min(1e-6)
    x8 = (x / sxs).to(torch.float8_e4m3fn)
    eidx = torch.randint(0, E, (S,), dtype=torch.int64, device=d)
    got = gemv(pk, sc, x8, eidx, N, K); torch.musa.synchronize()
    nibv = torch.tensor([0., .5, 1, 1.5, 2, 3, 4, 6, 0., -.5, -1, -1.5, -2, -3, -4, -6], device=d)
    nib = torch.stack([(pk & 0xF).long(), (pk >> 4).long()], -1).reshape(E, N, K)
    deq = nibv[nib] * torch.exp2(sc.float().reshape(E, N, K // 32) - 127.0).repeat_interleave(32, -1)
    want = torch.stack([deq[eidx[i]].float() @ x8.to(torch.bfloat16).float()[i] for i in range(S)])
    err = ((got.float() - want).abs().mean() / want.abs().mean()).item()
    print(f"正确性: 相对误差={err:.5f}", flush=True)
    E2 = 512
    pk2 = torch.randint(0, 256, (E2, N, K // 2), dtype=torch.uint8, device=d)
    sc2 = torch.randint(119, 123, (E2, N, K // 32), dtype=torch.uint8, device=d)
    ei2 = torch.randint(0, E2, (S,), dtype=torch.int64, device=d)
    for BM, MB, nw in ((64, 128, 4), (128, 128, 8), (64, 512, 4), (128, 256, 8)):
        try:
            gemv(pk2, sc2, x8, ei2, N, K, BM, MB); torch.musa.synchronize()
            t0 = time.perf_counter()
            for _ in range(3): gemv(pk2, sc2, x8, ei2, N, K, BM, MB)
            torch.musa.synchronize()
            us = (time.perf_counter() - t0) / 3 * 1e6
            print(f"BM={BM} MB={MB}: {us:7.1f} us/层  带宽={S*N*K*0.5/us/1e3:6.1f} GB/s", flush=True)
        except Exception as ex:
            print(f"BM={BM} MB={MB}: FAIL {type(ex).__name__} {str(ex)[:70]}", flush=True)
