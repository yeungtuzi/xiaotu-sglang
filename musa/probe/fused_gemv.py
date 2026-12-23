"""融合 packed GEMV：寄存器内 LUT 解 4-bit，与激活点积，无中间缓冲、无主机同步。"""
import time, torch, triton, triton.language as tl
d = "musa:0"

@triton.jit
def _packed_gemv(p_ptr, s_ptr, vt_ptr, x_ptr, e_ptr, o_ptr,
                 K: tl.constexpr, N: tl.constexpr,
                 BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    slot = tl.program_id(0)
    nb = tl.program_id(1)
    e = tl.load(e_ptr + slot).to(tl.int64)
    rn = nb * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    pbase = e * N * (K // 2) + rn * (K // 2)
    sbase = e * N * (K // 32) + rn * (K // 32)
    xb = x_ptr + slot * K
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        b = tl.load(p_ptr + pbase[:, None] + (rk // 2)[None, :])
        nib = tl.where((rk % 2)[None, :] == 0, b & 0xF, (b >> 4) & 0xF).to(tl.int32)
        sc = tl.load(s_ptr + sbase[:, None] + (rk // 32)[None, :]).to(tl.int32)
        val = tl.load(vt_ptr + nib) * tl.exp2((sc - 127).to(tl.float32))
        xv = tl.load(xb + rk).to(tl.float32)
        acc += tl.sum(val * xv[None, :], axis=1)
    tl.store(o_ptr + slot * N + rn, acc.to(tl.bfloat16))

VT = torch.tensor([0., .5, 1, 1.5, 2, 3, 4, 6, 0., -.5, -1, -1.5, -2, -3, -4, -6], device=d)

def fused_gemv(packed, scales, xslots, eidx, N, K, BLOCK_N=8, BLOCK_K=256):
    o = torch.empty((xslots.shape[0], N), dtype=torch.bfloat16, device=packed.device)
    _packed_gemv[(xslots.shape[0], triton.cdiv(N, BLOCK_N))](
        packed, scales, VT, xslots, eidx, o, K, N, BLOCK_N, BLOCK_K, num_warps=4)
    return o

if __name__ == "__main__":
    torch.manual_seed(0)
    E, K, N, S = 8, 2560, 1280, 10
    pk = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device=d)
    sc = torch.randint(119, 123, (E, N, K // 32), dtype=torch.uint8, device=d)
    xs = torch.randn(S, K, device=d, dtype=torch.bfloat16)
    eidx = torch.randint(0, E, (S,), dtype=torch.int64, device=d)
    got = fused_gemv(pk, sc, xs, eidx, N, K); torch.musa.synchronize()
    # 参考
    lutv = VT
    nib = torch.stack([(pk & 0xF).long(), (pk >> 4).long()], -1).reshape(E, N, K)
    deq = (lutv[nib] * torch.exp2(sc.float().reshape(E, N, K // 32) - 127.0).repeat_interleave(32, -1)).to(torch.bfloat16)
    want = torch.stack([deq[eidx[i]].float() @ xs[i].float() for i in range(S)]).to(torch.bfloat16)
    err = ((got.float() - want.float()).abs().mean() / want.float().abs().mean()).item()
    print(f"正确性: 相对误差={err:.5f}", flush=True)
    del deq
    E2 = 512
    pk2 = torch.randint(0, 256, (E2, N, K // 2), dtype=torch.uint8, device=d)
    sc2 = torch.randint(119, 123, (E2, N, K // 32), dtype=torch.uint8, device=d)
    ei2 = torch.randint(0, E2, (S,), dtype=torch.int64, device=d)
    for cfg in ((8, 256), (16, 512), (4, 1024), (32, 256)):
        bn, bk = cfg
        got = fused_gemv(pk2, sc2, xs, ei2, N, K, bn, bk); torch.musa.synchronize()
        t0 = time.perf_counter()
        for _ in range(3): fused_gemv(pk2, sc2, xs, ei2, N, K, bn, bk)
        torch.musa.synchronize()
        us = (time.perf_counter() - t0) / 3 * 1e6
        print(f"BLOCK_N={bn} BLOCK_K={bk}: {us:7.1f} us/层  有效带宽={S*N*K*0.5/us/1e3:6.1f} GB/s", flush=True)
