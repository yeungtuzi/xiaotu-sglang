"""融合 GroupedGemmaRMSNorm：一次 kernel 完成 分组 RMSNorm + (1+w) 缩放。

语义对齐 hyperconnection.py 的 fallback：
  x_grouped = x.view(..., G, H)
  var = mean(x_g^2, -1, keepdim)
  out = (x_g * rsqrt(var+eps)).flatten(-2) * (1 + w)
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _grouped_rmsnorm_kernel(
    x_ptr, w_ptr, out_ptr,
    G: tl.constexpr, H: tl.constexpr, EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    g = tl.program_id(0)
    row = tl.program_id(1)
    base = row.to(tl.int64) * (G * H) + g * H
    # pass 1: sumsq
    ss = tl.zeros([BLOCK], tl.float32)
    for k0 in range(0, H, BLOCK):
        offs = k0 + tl.arange(0, BLOCK)
        mask = offs < H
        x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        ss += x * x
    var = tl.sum(ss, axis=0) / H
    rstd = 1.0 / tl.sqrt(var + EPS)
    # pass 2: normalize + scale
    for k0 in range(0, H, BLOCK):
        offs = k0 + tl.arange(0, BLOCK)
        mask = offs < H
        x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + g * H + offs, mask=mask, other=0.0).to(tl.float32)
        y = x * rstd * (1.0 + w)
        tl.store(out_ptr + base + offs, y.to(tl.bfloat16), mask=mask)


def grouped_rmsnorm(x, w, groups, eps=1e-6):
    """x [T, groups*H] bf16; w [groups*H] fp32/bf16 -> [T, groups*H] bf16"""
    G = groups
    H = x.shape[-1] // G
    T = x.shape[0]
    out = torch.empty_like(x)
    _grouped_rmsnorm_kernel[(G, T)](x, w, out, G=G, H=H, EPS=eps, BLOCK=1024)
    return out


def ref_grouped_rmsnorm(x, w, groups, eps=1e-6):
    G = groups
    H = x.shape[-1] // G
    xf = x.float()
    xg = xf.view(*xf.shape[:-1], G, H)
    var = xg.pow(2).mean(dim=-1, keepdim=True)
    xn = (xg * torch.rsqrt(var + eps)).flatten(-2)
    return (xn * (1.0 + w.float())).to(x.dtype)


def selftest():
    torch.manual_seed(0)
    dev = "musa"
    G, H = 4, 2560
    for T in (1, 8):
        x = torch.randn(T, G * H, device=dev, dtype=torch.bfloat16)
        w = torch.randn(G * H, device=dev, dtype=torch.bfloat16) * 0.1
        got = grouped_rmsnorm(x, w, G)
        exp = ref_grouped_rmsnorm(x, w, G)
        err = (got.float() - exp.float()).abs().max().item()
        scale = exp.float().abs().max().item()
        print(f"norm T={T} max_abs_err={err:.5f} scale={scale:.2f} rel={err/max(scale,1e-6):.2e}")

    import time
    for T in (1, 8):
        x = torch.randn(T, G * H, device=dev, dtype=torch.bfloat16)
        w = torch.randn(G * H, device=dev, dtype=torch.bfloat16) * 0.1
        for name, fn in (("ref", ref_grouped_rmsnorm), ("fused", grouped_rmsnorm)):
            for _ in range(5):
                fn(x, w, G)
            torch.musa.synchronize()
            t0 = time.perf_counter()
            n = 50
            for _ in range(n):
                fn(x, w, G)
            torch.musa.synchronize()
            print(f"T={T:2d} {name:6s} {1e6*(time.perf_counter()-t0)/n:8.1f} us/call", flush=True)


if __name__ == "__main__":
    selftest()
