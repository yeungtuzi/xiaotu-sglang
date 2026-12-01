"""GPU-only decode measurement with a production-sized KV cache resident.

What is realistic here and what is not:
  * realistic: the KV cache is allocated at the size the service uses (~20 GiB of bf16),
    so the hot-expert weights compete with it for HBM exactly as in the service, and the
    weights are 17.7 MB (packed) / 35.4 MB (fp8) per slot, far past L2, so every read is a
    cold HBM read;
  * realistic: 40 layers per step, bs=1 -> 6 routed pairs, bs=4 -> 24 pairs;
  * NOT realistic: the weights are synthetic and no correctness is checked (the user asked
    for the GPU path only, no CPU stage, no accuracy goal). This measures time only.

Timing uses torch.musa.synchronize(), never an event, because after XTS_HOT_NOSTREAM the
pool records its event on the hot stream while the work runs on the caller's stream, so an
event wait no longer means "the work finished" - the previous 137 us / 1.55 TB/s numbers
were almost certainly enqueue time.
"""
import os
import sys
import time

import torch

sys.path.insert(0, "/h/sglang-qsa/python")
import hot_expert_pool as hep

H, I, E = 5120, 2304, 384
LAYERS = 40
SLOTS = int(os.environ.get("PROBE_SLOTS", "16"))
KV_GIB = float(os.environ.get("PROBE_KV_GIB", "20"))


def wall(fn, iters):
    for _ in range(3):
        fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.musa.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


def main():
    dev = torch.device("musa", 0)
    torch.musa.set_device(0)
    g = torch.Generator(device="cpu").manual_seed(0)
    # production-sized KV cache so HBM pressure matches the service
    kv_bytes = int(KV_GIB * (1 << 30))
    kv = torch.empty(kv_bytes // 2, dtype=torch.bfloat16, device=dev)   # bf16 elements
    kv.narrow(0, 0, 1 << 20).zero_()          # touch a little so it is really resident

    w13 = torch.randint(0, 256, (SLOTS, 2 * I, H // 2), dtype=torch.uint8, generator=g)
    w2 = torch.randint(0, 256, (SLOTS, H, I // 2), dtype=torch.uint8, generator=g)
    s13 = torch.full((SLOTS, 2 * I, H // 32), 127, dtype=torch.uint8)
    s2 = torch.full((SLOTS, H, I // 32), 127, dtype=torch.uint8)

    free0 = torch.musa.mem_get_info()[0] / (1 << 30)
    print(f"KV resident {KV_GIB:.0f} GiB, free after KV {free0:.1f} GiB", flush=True)

    for mode in ("fp8", "packed"):
        pool = hep.LayerHotPool(layer_id=0, num_experts=E, num_slots=SLOTS, H=H, I=I,
                                device=dev, w13_cpu=w13, w2_cpu=w2,
                                s13_u8_cpu=s13, s2_u8_cpu=s2,
                                seed_experts=list(range(SLOTS)), seed_prior=1,
                                packed=(mode == "packed"))
        for bs, pairs in ((1, 6), (4, 24)):
            x = torch.randn(bs, H, generator=g).to(torch.bfloat16).to(dev)
            toks = list(range(pairs)) if pairs <= bs else [i % bs for i in range(pairs)]
            slots = [i % SLOTS for i in range(pairs)]
            wts = [1.0 / pairs] * pairs
            PER = 8   # time a few steps, report per step

            def one_layer():
                hep.launch_gpu_hot_experts(pool, x, toks[:pairs], slots[:pairs], wts,
                                           T=bs)

            def one_step():
                for _ in range(LAYERS):
                    one_layer()

            us_layer = wall(one_layer, PER * LAYERS if False else 40)
            us_step = wall(one_step, PER)
            bytes_per_layer = pairs * (2 * I * H // 2 + H * I // 2) * (1 if mode == "packed" else 2)
            print(f"{mode:>6} bs={bs} pairs={pairs:>2}: layer {us_layer:7.1f} us  "
                  f"step(40L) {us_step / 1000:7.2f} ms  "
                  f"{bytes_per_layer / us_layer * 1e3:5.0f} GB/s  "
                  f"-> {1000 / (us_step / 1000):5.1f} tok/s", flush=True)
    torch.musa.synchronize()
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
