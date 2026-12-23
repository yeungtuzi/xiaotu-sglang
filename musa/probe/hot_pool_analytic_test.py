"""Closed-form check of the whole GPU hot-expert path (pool -> launch -> out).

Payload bytes are 0x22 (both nibbles = exactly 1.0) and the e8m0 scales differ per
32-element block, so for a single routed pair the expected value of every output element is
sum_k scale(k) * x[k], computable in closed form. Running it through
launch_gpu_hot_experts exercises the pool buffers, the kernel and the index_add_ assembly,
which is where the earlier random-payload checks were too weak to see missing writes.
"""
import sys

import torch

sys.path.insert(0, "/h/probe")
import hot_expert_pool as hep

H, I, S, P = 5120, 2304, 16, 6


def main():
    dev = torch.device("musa", 0)
    torch.musa.set_device(0)
    g = torch.Generator(device="cpu").manual_seed(9)
    ok = True
    for name, N, K, mode in (("w13", 2 * I, H, "packed"), ("w13", 2 * I, H, "fp8")):
        w13 = torch.full((S, N, K // 2), 0x22, dtype=torch.uint8)
        w2 = torch.full((S, H, I // 2), 0x22, dtype=torch.uint8)
        su = (torch.arange(K // 32).remainder(5) + 126).to(torch.uint8)
        # the pool keeps scales per output row: (slots, N, K//32)
        s13 = su[None, None, :].expand(S, N, K // 32).contiguous()
        su2 = (torch.arange(I // 32).remainder(5) + 126).to(torch.uint8)
        s2 = su2[None, None, :].expand(S, H, I // 32).contiguous()
        pool = hep.LayerHotPool(layer_id=0, num_experts=S, num_slots=S, H=H, I=I, device=dev,
                                w13_cpu=w13, w2_cpu=w2, s13_u8_cpu=s13, s2_u8_cpu=s2,
                                seed_experts=list(range(S)), seed_prior=1, packed=(mode == "packed"))
        x = torch.randn(P, H, generator=g).to(torch.float16).to(dev)
        out, ev = hep.launch_gpu_hot_experts(pool, x, list(range(P)), list(range(P)),
                                             [1.0] * P, T=P)
        ev.synchronize()
        import time
        for _ in range(5):
            o2, e2 = hep.launch_gpu_hot_experts(pool, x, list(range(P)), list(range(P)), [1.0] * P, T=P)
            e2.synchronize()
        torch.musa.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            o2, e2 = hep.launch_gpu_hot_experts(pool, x, list(range(P)), list(range(P)), [1.0] * P, T=P)
            e2.synchronize()
        us = (time.perf_counter() - t0) / 20 * 1e6
        mb = P * (N * K // 2 + H * I // 2) / 1e6
        print(f"   launch: {us:.1f} us for {mb:.0f} MB -> {mb / us * 1e3:.0f} GB/s", flush=True)
        got = out.float().cpu()[:P, :N // 4]
        # Closed form for the whole chain: with every magnitude equal to 1.0, the w13
        # output is the same for every row (S13), act = silu(clamp(S13))*clamp(S13), and the
        # w2 output is S2 * act, again the same for every row.
        x64 = x.cpu().float().to(torch.float64)
        s13_k = torch.exp2(su.float() - 127.0).repeat_interleave(32).to(torch.float64)
        s2_k = torch.exp2(su2.float() - 127.0).repeat_interleave(32).to(torch.float64)
        S2 = s2_k.sum().item()
        LIM = 10.0
        refs = []
        for t in range(P):                      # each routed token has its own x row
            S13 = (s13_k * x64[t]).sum().item()
            g13 = max(-LIM, min(LIM, S13))
            act = g13 / (1.0 + __import__("math").exp(-g13)) * g13
            refs.append(S2 * act)
        ref_row = refs[0]
        ref_vec = torch.tensor(refs, dtype=torch.float64)
        # the fp8/packed pool returns the whole layer output; take the first P rows
        finite = torch.isfinite(got)
        z = (got == 0)
        cols = torch.nonzero(z.any(dim=0)).flatten().tolist()
        print(f"   zeros={int(z.sum())} zero_cols={cols[:10]} n_zero_cols={len(cols)}"
              f" mod64={[c % 64 for c in cols[:6]]}", flush=True)
        err = ((got.to(torch.float64) - ref_vec[:, None]).abs() / ref_vec.abs()[:, None]).max().item()
        print(f"{mode:>6} {name}: shape={tuple(got.shape)} nonfinite={int((~finite).sum())} "
              f"rel_max={err:.2e} got0={got[0, 0].item():.1f} ref={ref_row:.1f}", flush=True)
        ok = ok and err < 5e-3 and int((~finite).sum()) == 0
    print("ALL PASS" if ok else "FAILURES")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
