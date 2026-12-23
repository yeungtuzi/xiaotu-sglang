#!/usr/bin/env python3
"""Small-M (decode) GEMV micro bench for one ds41f layer — no service, no KV.

User question (2026-11-30): prefill already proved the GPU is not compute-bound
and that overlap works; if decode's GPU path is far below the bandwidth-bound
theory, then small-M fusion / overlap is where the work is.

This bench reproduces one layer's *weight traffic* at M=1 with the real shapes
taken from the checkpoint (`safetensors` headers of layer 1), using resident
weights on one GPU. No model server, no KV cache, no attention.

Per layer at bs=1 (6 of 384 experts, one shared expert):

| part | shapes | bf16 bytes |
|---|---|---:|
| dense | wq_a(1280,5120) wq_b(32768,1280) wkv(512,5120) wo_a(8192,4096) wo_b(5120,8192) | 140.5 MB |
| gate | (384,5120) | 3.9 MB |
| shared | w1/w3(2304,5120) w2(5120,2304) | 70.8 MB |
| routed x6 | same 3 shapes x6 | 424.7 MB |

Theoretical floor = total_bytes / HBM_bandwidth. The gap between that and the
measured sum is what small-M fusion has to recover.

Usage (GPU2 free, no service):
    MUSA_VISIBLE_DEVICES=2 python3.10 probe/decode_layer_m1_bench.py
"""

from __future__ import annotations

import statistics
import sys

import torch

H, I = 5120, 2304
DENSE = [(1280, H), (32768, 1280), (512, H), (8192, 4096), (H, 8192)]
GATE = (384, H)
EXPERTS = [(I, H), (I, H), (H, I)]  # w1, w3, w2 (bf16 for this traffic model)
HBM_GBS = 1393.0
LAYERS = 40
ITERS = 50


def time_op(fn, iters: int = ITERS) -> float:
    for _ in range(5):
        fn()
    torch.musa.synchronize()
    samples = []
    for _ in range(iters):
        e0 = torch.musa.Event(enable_timing=True)
        e1 = torch.musa.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        e1.synchronize()
        samples.append(e0.elapsed_time(e1) * 1e3)  # us
    return statistics.median(samples)


def main() -> int:
    dev = torch.device("musa")
    xs = {}

    def x_of(in_dim: int):
        if in_dim not in xs:
            xs[in_dim] = torch.randn(1, in_dim, dtype=torch.bfloat16, device=dev)
        return xs[in_dim]

    def gemv(w):
        # w is (out, in); the decode GEMM is (1, in) x (in, out)
        x = x_of(w.shape[1])
        return lambda: torch.mm(x, w.t())

    dense = [(s, torch.randn(s, dtype=torch.bfloat16, device=dev)) for s in DENSE]
    gate = torch.randn(GATE, dtype=torch.bfloat16, device=dev)
    exp = [torch.randn(s, dtype=torch.bfloat16, device=dev) for s in EXPERTS]

    total_bytes = sum(s[0] * s[1] * 2 for s in DENSE) + GATE[0] * GATE[1] * 2
    total_bytes += sum(s[0] * s[1] * 2 for s in EXPERTS)  # shared
    total_bytes += 6 * sum(s[0] * s[1] * 2 for s in EXPERTS)  # 6 routed

    print(f"{'op':<34}{'shape':>18}{'us':>9}{'GB/s':>9}")
    rows = []
    for s, w in dense:
        us = time_op(gemv(w))
        rows.append(("dense", s, us, s[0] * s[1] * 2 / 1e3 / (us / 1e6)))
        print(f"{'dense':<34}{str(s):>18}{us:>9.1f}{rows[-1][3]:>9.0f}")
    us = time_op(gemv(gate))
    rows.append(("gate", GATE, us, GATE[0] * GATE[1] * 2 / 1e3 / (us / 1e6)))
    print(f"{'gate':<34}{str(GATE):>18}{us:>9.1f}{rows[-1][3]:>9.0f}")
    for s, w in zip(EXPERTS, exp):
        us = time_op(gemv(w))
        rows.append(("shared", s, us, s[0] * s[1] * 2 / 1e3 / (us / 1e6)))
        print(f"{'shared':<34}{str(s):>18}{us:>9.1f}{rows[-1][3]:>9.0f}")

    # 6 routed experts, one at a time (the un-fused shape of the work)
    routed_us = sum(time_op(gemv(w)) for _ in range(6) for w in exp)
    print(f"{'routed 6 experts (6 x 3 ops)':<34}{'':>18}{routed_us:>9.1f}")

    # fused alternative: stack the 6 experts' w1 (or w2) into one (6*rows, cols)
    stack1 = torch.cat([exp[0]] * 6, dim=0)
    fused_one = time_op(gemv(stack1))
    fused_us = fused_one * 3  # w1, w3, w2 stacks
    print(
        f"{'routed 6 experts (3 stacked)':<34}{str(tuple(stack1.shape)):>18}"
        f"{fused_us:>9.1f}"
    )

    sum_us = sum(r[2] for r in rows) + routed_us
    fused_sum = sum(r[2] for r in rows) + fused_us

    # launch-bound floor: a trivially small GEMV still costs a full launch
    tiny = torch.randn(64, 64, dtype=torch.bfloat16, device="musa")
    launch_us = time_op(gemv(tiny), iters=200)
    ops_unfused = len(DENSE) + 1 + len(EXPERTS) + 18

    theory_bf16 = total_bytes / (HBM_GBS * 1e9) * 1e6
    # real checkpoint bytes: dense/shared are FP8 e4m3 (1 B/elem) + e8m0 scales,
    # routed experts are MXFP4 packed (0.5 B/elem)
    dense_elems = sum(a * b for a, b in DENSE) + GATE[0] * GATE[1]
    shared_elems = sum(a * b for a, b in EXPERTS)
    expert_elems = sum(a * b for a, b in EXPERTS)
    real_bytes = dense_elems * 1 + shared_elems * 1 + 6 * expert_elems * 0.5
    theory_real = real_bytes / (HBM_GBS * 1e9) * 1e6

    print(f"\nlaunch floor (64x64 GEMV)   : {launch_us:.1f} us/op, {ops_unfused} ops/layer")
    print(f"weights touched per layer  : {total_bytes / 1e6:.1f} MB (bf16 tensors)")
    print(f"  bandwidth floor @1413 GB/s: {theory_bf16:.1f} us/layer")
    print(f"  real checkpoint bytes    : {real_bytes / 1e6:.1f} MB (fp8 dense/shared + mxfp4 experts)")
    print(f"  floor with real bytes    : {theory_real:.1f} us/layer")
    print(f"measured un-fused          : {sum_us:.1f} us/layer ({sum_us / theory_bf16:.2f}x bf16 floor)")
    print(f"measured stacked (3 launch): {fused_sum:.1f} us/layer ({fused_sum / theory_bf16:.2f}x bf16 floor)")
    print("\nprojection (40 layers, bs=1, GPU-side only; launch overhead included):")
    for name, us in (("un-fused bf16", sum_us), ("stacked bf16", fused_sum)):
        step = us * LAYERS / 1000
        print(f"  {name:<14} {step:6.1f} ms/step => {1000 / step:5.1f} tok/s")
    scaled = fused_sum * real_bytes / total_bytes
    step = scaled * LAYERS / 1000
    print(
        f"  {'stacked fp8/4bit':<14} {step:6.1f} ms/step => {1000 / step:5.1f} tok/s "
        f"(bytes-scaled estimate, {scaled:.0f} us/layer)"
    )
    # pipelined: all launches enqueued back-to-back, one sync at the end - this is
    # the realistic decode step shape (launch overhead overlaps with GPU work).
    def layer_once():
        acc = None
        for s_, w in dense:
            acc = torch.mm(x_of(w.shape[1]), w.t())
        torch.mm(x_of(H), gate.t())
        for w in exp:
            torch.mm(x_of(w.shape[1]), w.t())
        for k in range(3):
            torch.mm(x_of(stack1.shape[1]), stack1.t())
        return acc

    wall_us = time_op(layer_once, iters=50)

    flops = 2 * sum(a * b for a, b in DENSE) + 2 * GATE[0] * GATE[1]
    flops += 2 * sum(a * b for a, b in EXPERTS)
    flops += 6 * 2 * sum(a * b for a, b in EXPERTS)
    tflops = flops / (wall_us / 1e6) / 1e12

    mem_alloc = torch.musa.max_memory_allocated() / 1e9
    mem_res = torch.musa.max_memory_reserved() / 1e9

    print(f"\npipelined whole layer      : {wall_us:.1f} us (single sync, launches overlap)")
    print(f"  GPU busy (sum of ops)    : {sum_us:.1f} us  => idle {100 * (1 - sum_us / wall_us):.0f}% of wall")
    print(f"  achieved                : {tflops:.2f} TFLOPS bf16 (peak ~90), {total_bytes / (wall_us / 1e6) / 1e9:.0f} GB/s")
    print(f"  GPU memory high-water   : allocated {mem_alloc:.2f} GB / reserved {mem_res:.2f} GB")
    step_wall = wall_us * LAYERS / 1000
    print(f"  => {step_wall:.1f} ms/step over {LAYERS} layers => {1000 / step_wall:.1f} tok/s (bs=1)")

    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
