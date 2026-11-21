"""decode MoE 全 fp8 张量核 GEMV：W[BM,K] @ x[K,8]，无转置、无主机同步、无 bf16 计算。
   权重 packed MXFP4 在寄存器内 LUT 解成 fp8；激活 fp8 复制到 8 列以启用张量核。"""
import time, torch, triton, triton.language as tl
d = "musa:0"


@triton.jit
def _k(p_ptr, s_ptr, vt_ptr, x_ptr, e_ptr, o_ptr,
       K: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, MB: tl.constexpr):
    slot = tl.program_id(0)
    nb = tl.program_id(1)
    e = tl.load(e_ptr + slot).to(tl.int64)
    rn = nb * BM + tl.arange(0, BM)
    acc = tl.zeros((BM, 8), dtype=tl.float32)
    pbase = e * N * (K // 2) + rn * (K // 2)
    sbase = e * N * (K // 32) + rn * (K // 32)
    xb = x_ptr + slot * K
    NG: tl.constexpr = MB // 16
    for k0 in range(0, K // 2, MB):
        rb = k0 + tl.arange(0, MB)
        b = tl.load(p_ptr + pbase[:, None] + rb[None, :]).to(tl.int32)
        sg = tl.load(s_ptr + sbase[:, None] + (k0 // 16 + tl.arange(0, NG))[None, :]).to(tl.int32)
        mul_g = tl.exp2((sg - 127).to(tl.float32))
        mul = tl.reshape(tl.broadcast_to(mul_g[:, :, None], (BM, NG, 16)), (BM, MB))
        lo = (tl.load(vt_ptr + (b & 0xF)) * mul).to(tl.float8e4nv)      # [BM, MB] fp8
        hi = (tl.load(vt_ptr + ((b >> 4) & 0xF)) * mul).to(tl.float8e4nv)
        xe = tl.load(xb + 2 * rb).to(tl.float8e4nv)                     # [MB] fp8
        xo = tl.load(xb + 2 * rb + 1).to(tl.float8e4nv)
        xe2 = tl.broadcast_to(xe[:, None], (MB, 8))
        xo2 = tl.broadcast_to(xo[:, None], (MB, 8))
        acc += tl.dot(lo, xe2, out_dtype=tl.float32)
        acc += tl.dot(hi, xo2, out_dtype=tl.float32)
    tl.store(o_ptr + slot * N + rn, tl.max(acc, axis=1).to(tl.bfloat16))


VT = torch.tensor([0., .5, 1, 1.5, 2, 3, 4, 6, 0., -.5, -1, -1.5, -2, -3, -4, -6], device=d)


def run(pk, sc, xs, ei, N, K, BM, MB, nw=4):
    o = torch.empty((xs.shape[0], N), dtype=torch.bfloat16, device=pk.device)
    _k[(xs.shape[0], triton.cdiv(N, BM))](pk, sc, VT, xs, ei, o, K, N, BM, MB, num_warps=nw)
    return o


if __name__ == "__main__":
    torch.manual_seed(0)
    K, N, S, E = 2560, 1280, 10, 8
    pk = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device=d)
    sc = torch.randint(119, 123, (E, N, K // 32), dtype=torch.uint8, device=d)
    xs = torch.randn(S, K, device=d, dtype=torch.bfloat16)
    sxs = (xs.abs().max() / 448.0).clamp_min(1e-6)
    x8 = (xs / sxs).to(torch.float8_e4m3fn)
    ei = torch.randint(0, E, (S,), dtype=torch.int64, device=d)
    got = run(pk, sc, x8, ei, N, K, 32, 128); torch.musa.synchronize()
    nib = torch.stack([(pk & 0xF).long(), (pk >> 4).long()], -1).reshape(E, N, K)
    deq = VT[nib] * torch.exp2(sc.float().reshape(E, N, K // 32) - 127.0).repeat_interleave(32, -1)
    want = torch.stack([deq[ei[i]].float() @ x8.to(torch.bfloat16).float()[i] for i in range(S)])
    print("相对误差:", float(((got.float() - want).abs().mean() / want.abs().mean())), flush=True)
    E2 = 512
    pk2 = torch.randint(0, 256, (E2, N, K // 2), dtype=torch.uint8, device=d)
    sc2 = torch.randint(119, 123, (E2, N, K // 32), dtype=torch.uint8, device=d)
    ei2 = torch.randint(0, E2, (S,), dtype=torch.int64, device=d)
    best = None
    for BM in (16, 32, 64, 128):
        for MB in (64, 128, 256):
            for nw in (4, 8):
                try:
                    run(pk2, sc2, x8, ei2, N, K, BM, MB, nw); torch.musa.synchronize()
                    t0 = time.perf_counter()
                    for _ in range(3): run(pk2, sc2, x8, ei2, N, K, BM, MB, nw)
                    torch.musa.synchronize()
                    us = (time.perf_counter() - t0) / 3 * 1e6
                    if best is None or us < best[0]: best = (us, BM, MB, nw)
                except Exception:
                    pass
    print(f"最佳: {best[0]:.1f} us/层 BM={best[1]} MB={best[2]} warps={best[3]} 带宽={S*N*K*0.5/best[0]/1e3:.1f} GB/s", flush=True)
