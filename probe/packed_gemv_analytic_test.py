"""Analytic test for the packed MXFP4 GEMV: exact expected values, no random reference.

Two properties make this a much sharper tool than a random-payload comparison:

  * payload bytes are 0x21 everywhere, i.e. both nibbles decode to exactly 1.0, so the
    dot product is sum_k scale(k) * x[k] - no dequant error, no fp32 reference to drift;
  * scales are constant *within* a 32-element MXFP4 block but differ *between* blocks
    (2^(b mod 5)), so any error in the block index (e.g. using k/8 instead of k/4 for
    word k) or in the per-element broadcast shows up as a wrong value, which a
    constant-scale test (the previous hot_pool_packed_test.py) cannot see at all.

Expectation is built directly in torch from the same rule and compared elementwise, so a
failure points at the kernel, not at the harness.
"""
import sys
import torch

sys.path.insert(0, "/h/sglang-qsa/python" if "/h" in sys.path[0] else "/h/probe")
import torch as _t  # noqa: F401


def expected(x, N: int, K: int, S: int, eidx, s32):
    """sum_k 2^(s32[e, k//32] - 127) * x[k] for every row, magnitude 1 everywhere."""
    out = torch.empty((eidx.numel(), N), dtype=torch.float64)
    for t, e in enumerate(eidx.tolist()):
        # every 32-row group carries the same block scales, so row 0 represents them all
        sc = torch.exp2(s32[e, 0].to(torch.float64).cpu() - 127.0)       # (K/32,)
        per_k = sc.repeat_interleave(32)                                  # (K,)
        out[t] = (per_k * x[t].cpu().float().to(torch.float64)).sum()
    return out


def main():
    import hot_expert_pool as hep
    dev = torch.device("musa", 0)
    torch.musa.set_device(0)
    H, I, S, P = 5120, 2304, 6, 6   # grid dim 0 is the slot count, so S must equal P
    eidx = torch.arange(P, device=dev, dtype=torch.int64)
    g = torch.Generator(device="cpu").manual_seed(3)
    ok_all = True
    for name, N, K in (("w13", 2 * I, H), ("w2", H, I)):
        # 0x22 -> low nibble 2 (1.0) and high nibble 2 (1.0): magnitude exactly 1 everywhere
        packed = (torch.full((S, N, K // 2), 0x22, dtype=torch.uint8, device=dev))
        # per-block scales that differ between blocks: 2^(b mod 5) with b = k//32
        s32 = torch.empty((S, K // 32), dtype=torch.uint8, device=dev)
        s32[:] = torch.arange(K // 32, device=dev, dtype=torch.int32).remainder(5).to(torch.uint8) + 126
        s_buf = torch.zeros((S, N // 32, K // 32), dtype=torch.uint8, device=dev)
        s_buf[:] = s32[:, None, :].expand(S, N // 32, K // 32)
        x = torch.randn(P, K, generator=g).to(torch.float16).to(dev)
        out = hep.packed_gemv(packed, s_buf, x, eidx, N, K).float().cpu()
        exp = expected(x, N, K, S, eidx, s_buf)
        # every row is the same sum, so compare against a full reference row
        ref = torch.stack([exp[t] * 0 + exp[t][0] for t in range(P)])
        bad = torch.isnan(out) | torch.isinf(out)
        idx = torch.nonzero(bad)[:12].tolist()
        print("   per-slot bad:", bad.sum(dim=1).tolist(), "first pairs:", idx, flush=True)
        if idx:
            t0_, c0 = idx[0]
            print("   out:", out[t0_, c0].item(), "ref:", ref[t0_, c0].item(),
                  "col%32:", c0 % 32, "row%16:", c0 % 16, flush=True)
        err = ((out - ref).abs() / ref.abs().max()).max().item()
        print(f"{name}: N={N} K={K} rel_max={err:.2e}", "OK" if err < 5e-3 else "FAIL", flush=True)
        ok_all = ok_all and err < 5e-3
    print("ALL PASS" if ok_all else "FAILURES")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
