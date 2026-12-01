#!/usr/bin/env python3
"""Packed-slot hot pool: does the 4-bit in-kernel decode match a dequant reference?

Runs on GPU2 with no service and no model: builds a two-slot pool, seeds two random
4-bit experts, then compares ``launch_gpu_hot_experts`` against a torch reference that
dequantises the same bytes (16-entry LUT x 2**(scale-127)) and does the swiglu + down
projection in bf16.

Usage (GPU2, no service):
    MUSA_VISIBLE_DEVICES=2 python3.10 probe/hot_pool_packed_test.py
"""

import sys

import torch

sys.path.insert(0, "/h/sglang-qsa/python")
sys.path.insert(0, "/h/probe")

from sglang.srt.layers.moe import hot_expert_pool as hep  # noqa: E402

H, I = 5120, 2304
NIB = torch.tensor(hep._NIB_VALS, dtype=torch.float32)


def dequant(packed: torch.Tensor, scales: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """packed [n, k/2] uint8 + scales [n, k/32] uint8 -> float32 [n, k]."""
    b = packed.to(torch.int64)
    lo = NIB[(b & 0xF).reshape(-1)]
    hi = NIB[((b >> 4) & 0xF).reshape(-1)]
    w = torch.stack((lo, hi), dim=1).reshape(n, k)
    mul = torch.exp2((scales.to(torch.float32) - 127.0)).repeat_interleave(32, dim=1)
    return w * mul


def main() -> int:
    dev = torch.device("musa", 0)
    torch.musa.set_device(0)
    g = torch.Generator(device="cpu").manual_seed(0)

    def mk(shape, high):
        return torch.randint(0, high, shape, generator=g, dtype=torch.uint8)

    w13 = mk((2, 2 * I, H // 2), 256)
    w2 = mk((2, H, I // 2), 256)
    s13 = torch.full((2, 2 * I, H // 32), 127, dtype=torch.uint8)
    s2 = torch.full((2, H, I // 32), 127, dtype=torch.uint8)

    pool = hep.LayerHotPool(
        layer_id=0, num_experts=2, num_slots=2, H=H, I=I, device=dev,
        w13_cpu=w13, w2_cpu=w2, s13_u8_cpu=s13, s2_u8_cpu=s2,
        seed_experts=[0, 1], seed_prior=1, packed=True,
    )
    print(f"pool packed_mode={pool.packed_mode} used_slots={pool.used_slots}")

    x = (torch.randn(2, H, generator=g) * 0.1).bfloat16().to(dev)
    out, ev = hep.launch_gpu_hot_experts(pool, x, [0, 1], [0, 1], [1.0, 1.0], T=2)
    ev.synchronize()
    torch.musa.synchronize()

    ref = torch.zeros(2, H, dtype=torch.float32)
    for slot in (0, 1):
        w13f = dequant(w13[slot], s13[slot], 2 * I, H).to(dev)
        w2f = dequant(w2[slot], s2[slot], H, I).to(dev)
        gate_up = x[slot].float() @ w13f.t()
        g_, u_ = gate_up[:I], gate_up[I:]
        g_ = g_.clamp(-10.0, 10.0)
        u_ = u_.clamp(-10.0, 10.0)
        act = (g_ * torch.sigmoid(g_)) * u_
        ref[slot] = act @ w2f.t()

    got = out.float().cpu()
    denom = ref.abs().max().item()
    rel = (got - ref.cpu()).abs().max().item() / denom
    denom2 = ref.float().norm().item()
    rel_l2 = (got - ref.cpu()).norm().item() / denom2 if denom2 else 0.0
    print(f"rel_err(max)={rel:.2e}  rel_err(L2)={rel_l2:.2e}  |ref|max={denom:.2e}")
    ok = rel < 5e-2 and rel_l2 < 5e-2
    print("ALL PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
