"""hyperconnection 融合 kernel（combine: GEMV[hc,H] + sigmoid gate + 注入 合成 1 个；
mix 尾部: 权重乘 + 4 流均值 合成 1 个）。含参考实现与数值自检。"""
import torch
import triton
import triton.language as tl


@triton.jit
def _combine_inject_kernel(
    block_ptr, resid_ptr, w_ptr, norm_ptr, out_ptr,
    H: tl.constexpr, HC: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """out[row, c*H+j] = resid[row, c*H+j] + block[row, j] * g[row, c]
       g[row, c] = 2*sigmoid(dot(norm[row, :], w[c, :]) / HC)"""
    c = tl.program_id(0)
    blk = tl.program_id(1)
    row = tl.program_id(2)
    offs_j = blk * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_j = offs_j < H
    g0 = 0.0
    norm_base = norm_ptr + row.to(tl.int64) * H
    w_base = w_ptr + c.to(tl.int64) * H
    for k0 in range(0, H, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < H
        x = tl.load(norm_base + offs_k, mask=mask_k, other=0.0).to(tl.float32)
        w = tl.load(w_base + offs_k, mask=mask_k, other=0.0).to(tl.float32)
        g0 += tl.sum(w * x, axis=0)
    gate = 2.0 * tl.sigmoid(g0 / HC)
    base = row.to(tl.int64) * (HC * H) + c.to(tl.int64) * H
    res = tl.load(resid_ptr + base + offs_j, mask=mask_j, other=0.0).to(tl.float32)
    blk_v = tl.load(block_ptr + row.to(tl.int64) * H + offs_j, mask=mask_j, other=0.0).to(tl.float32)
    tl.store(out_ptr + base + offs_j, (res + blk_v * gate).to(tl.bfloat16), mask=mask_j)


@triton.jit
def _mix_mean_kernel(gate_ptr, x_ptr, out_ptr, H: tl.constexpr, HC: tl.constexpr,
                     BLOCK: tl.constexpr):
    """out[row, j] = mean_c(gate[row, c*H+j] * x[row, c*H+j])"""
    row = tl.program_id(0)
    blk = tl.program_id(1)
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < H
    acc = tl.zeros([BLOCK], tl.float32)
    base = row.to(tl.int64) * (HC * H)
    for c in tl.static_range(HC):
        g = tl.load(gate_ptr + base + c * H + offs, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + base + c * H + offs, mask=mask, other=0.0).to(tl.float32)
        acc += g * x
    tl.store(out_ptr + row.to(tl.int64) * H + offs, (acc / HC).to(tl.bfloat16), mask=mask)


def hc_combine_inject(block_output, residual, inject_weight, normed_residual, hc):
    T, HC_H = residual.shape
    H = HC_H // hc
    out = torch.empty_like(residual)
    BLOCK_N = 1024
    grid = (hc, triton.cdiv(H, BLOCK_N), T)
    _combine_inject_kernel[grid](
        block_output, residual, inject_weight, normed_residual, out,
        H=H, HC=hc, BLOCK_N=BLOCK_N, BLOCK_K=512,
    )
    return out


def hc_mix_mean(gate, x_normed, hc):
    T, HC_H = x_normed.shape
    H = HC_H // hc
    out = torch.empty((T, H), dtype=x_normed.dtype, device=x_normed.device)
    BLOCK = 1024
    grid = (T, triton.cdiv(H, BLOCK))
    _mix_mean_kernel[grid](gate, x_normed, out, H=H, HC=hc, BLOCK=BLOCK)
    return out


def ref_combine(block_output, residual, inject_weight, normed_residual, hc):
    import torch.nn.functional as F
    H = residual.shape[-1] // hc
    R = residual.unflatten(-1, (hc, H))
    g = 2 * torch.sigmoid(F.linear(normed_residual, inject_weight) / hc)
    inj = block_output.unsqueeze(-2) * g.unsqueeze(-1)
    return (R + inj).flatten(-2)


def ref_mix_tail(gate, x_normed, hc):
    H = x_normed.shape[-1] // hc
    return (gate.unflatten(-1, (hc, H)) * x_normed.unflatten(-1, (hc, H))).mean(dim=-2)


def selftest():
    torch.manual_seed(0)
    dev = "musa"
    H, HC = 2560, 4
    for T in (1, 4):
        block = torch.randn(T, H, device=dev, dtype=torch.bfloat16)
        resid = torch.randn(T, HC * H, device=dev, dtype=torch.bfloat16)
        w = torch.randn(HC, H, device=dev, dtype=torch.bfloat16) * 0.05
        norm = torch.randn(T, H, device=dev, dtype=torch.bfloat16)
        got = hc_combine_inject(block, resid, w, norm, HC)
        exp = ref_combine(block, resid, w, norm, HC)
        err = (got.float() - exp.float()).abs().max().item()
        scale = exp.float().abs().max().item()
        print(f"combine T={T} max_abs_err={err:.5f} scale={scale:.2f} rel={err/max(scale,1e-6):.2e}")

        gate = torch.rand(T, HC * H, device=dev, dtype=torch.bfloat16)
        xn = torch.randn(T, HC * H, device=dev, dtype=torch.bfloat16)
        got2 = hc_mix_mean(gate, xn, HC)
        exp2 = ref_mix_tail(gate, xn, HC)
        err2 = (got2.float() - exp2.float()).abs().max().item()
        print(f"mixtail T={T} max_abs_err={err2:.6f}")


def bench():
    import time
    dev = "musa"
    H, HC = 2560, 4
    for T in (1, 8):
        block = torch.randn(T, H, device=dev, dtype=torch.bfloat16)
        resid = torch.randn(T, HC * H, device=dev, dtype=torch.bfloat16)
        w = torch.randn(HC, H, device=dev, dtype=torch.bfloat16) * 0.05
        norm = torch.randn(T, H, device=dev, dtype=torch.bfloat16)
        gate = torch.rand(T, HC * H, device=dev, dtype=torch.bfloat16)
        xn = torch.randn(T, HC * H, device=dev, dtype=torch.bfloat16)
        for name, fn, args in (
            ("combine_ref", ref_combine, (block, resid, w, norm, HC)),
            ("combine_fused", hc_combine_inject, (block, resid, w, norm, HC)),
            ("mixtail_ref", ref_mix_tail, (gate, xn, HC)),
            ("mixtail_fused", hc_mix_mean, (gate, xn, HC)),
        ):
            for _ in range(5):
                fn(*args)
            torch.musa.synchronize()
            t0 = time.perf_counter()
            n = 50
            for _ in range(n):
                fn(*args)
            torch.musa.synchronize()
            print(f"T={T:2d} {name:14s} {1e6*(time.perf_counter()-t0)/n:8.1f} us/call", flush=True)


if __name__ == "__main__":
    selftest()
    bench()
