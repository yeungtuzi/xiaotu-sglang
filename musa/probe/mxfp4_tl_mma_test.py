"""Numerics for the MMA formulation: random payload, expert loop, vs fp32 reference."""
import sys
import torch

sys.path.insert(0, "/h/probe")
sys.path.insert(0, "/h/sglang-qsa/python")
import mxfp4_gemv_tl as tl4

VT = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                   0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def ref_of(packed, scales, x):
    b, n, _ = packed.shape
    k = x.shape[1]
    by = packed.to(torch.long)
    w = torch.empty(b, n, k, dtype=torch.float32)
    w[..., 0::2] = VT[by & 15]
    w[..., 1::2] = VT[(by >> 4) & 15]
    sc = torch.exp2(scales.float() - 127.0).repeat_interleave(32, 1).repeat_interleave(32, 2)
    if b == 1:
        w = w.expand(x.shape[0], n, k)
        sc = sc.expand(x.shape[0], n, k)
    return torch.einsum("bnk,bk->bn", w * sc, x.float())


def main():
    dev = torch.device("musa", 0)
    torch.manual_seed(0)
    ok = True
    for (b, n, k, bn, kb, st) in [(1, 128, 512, 128, 64, 1), (1, 128, 512, 128, 64, 3),
                              (1, 4608, 5120, 128, 64, 1), (1, 4608, 5120, 128, 64, 3)]:
        packed = torch.randint(0, 256, (b, n, k // 2), dtype=torch.uint8)
        scales = torch.randint(120, 133, (b, n // 32, k // 32), dtype=torch.uint8)
        x = torch.randn(b, k).bfloat16()
        out = tl4.mxfp4_gemv_mma(x.to(dev), packed[0].to(dev), scales[0].to(dev), bn=bn, kb=kb, stages=st)
        got = out[0].unsqueeze(0).float().cpu()  # [1, n]; out[:, 0] was a scalar
        want = ref_of(packed, scales, x)
        rel = ((got - want).abs() / want.abs().max()).max().item()
        l2 = (torch.linalg.vector_norm(got - want) / torch.linalg.vector_norm(want)).item()
        good = rel < 5e-2
        ok &= good
        print(f"n={n:>5} k={k:>5} bn={bn} kb={kb} st={st}: rel_max={rel:.2e} rel_L2={l2:.2e} "
              f"|ref|max={want.abs().max().item():.1f} {'OK' if good else 'FAIL'}", flush=True)
    print("ALL PASS" if ok else "SOME FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
