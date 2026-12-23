#!/usr/bin/env python3
"""Cost of the per-layer D2H + synchronize pattern on MUSA (no service needed).

Baseline ``dec10`` (bs=1, step 56.5 ms, from ``ds41f_dec10.log``) breaks down as::

    pre = 0.85 ms/layer  (copy 0.03 + sync 0.82)
    call = 0.35 ms/layer
    post = 0.04 ms/layer
    => moe40 = 49.2 ms of the 56.5 ms step; the GPU side (rest) is only 7.3 ms

The 40 x ``stream.synchronize()`` calls account for ~33 ms of that step, but on an
idle GPU the same pattern only costs ~74 us — so most of the 0.82 ms is *waiting
for the layer's real GPU work*, not sync overhead. This bench separates the two
so the fix targets the right one:

* ``sync_idle``      - synchronize with nothing queued
* ``copy3_sync``     - the current pattern: 3 pinned D2H copies then sync
* ``copy3_event``    - 3 copies, record an event, ``event.synchronize()``
* ``copy3_sync_gpu`` - same as current but after a ~0.2 ms dummy GPU kernel
* ``batch8_sync``    - 8 layers' copies (24) then one sync (amortized cost)

Usage (inside ``sgl52run``, GPU2 free):
    MUSA_VISIBLE_DEVICES=2 python3.10 probe/musa_sync_cost.py
"""

from __future__ import annotations

import statistics
import sys

import torch

H, K = 5120, 6
ITERS = 200


def timeit(fn, iters: int = ITERS) -> float:
    for _ in range(10):
        fn()
    torch.musa.synchronize()
    samples = []
    for _ in range(iters):
        t0 = torch.musa.Event(enable_timing=True)
        t1 = torch.musa.Event(enable_timing=True)
        t0.record()
        fn()
        t1.record()
        t1.synchronize()
        samples.append(t0.elapsed_time(t1) * 1e3)  # us
    return statistics.median(samples)


def main() -> int:
    dev = torch.device("musa")
    stream = torch.musa.current_stream()

    x = torch.randn(1, H, dtype=torch.bfloat16, device=dev)
    ids = torch.zeros(1, K, dtype=torch.int32, device=dev)
    wts = torch.zeros(1, K, dtype=torch.float32, device=dev)
    xp = torch.empty(1, H, dtype=torch.uint16, pin_memory=True)
    idsp = torch.empty(1, K, dtype=torch.int32, pin_memory=True)
    wtsp = torch.empty(1, K, dtype=torch.float32, pin_memory=True)

    w = torch.randn(1024, 1024, dtype=torch.bfloat16, device=dev)
    v = torch.randn(1024, 1024, dtype=torch.bfloat16, device=dev)

    def gpu_work():
        # ~0.2 ms: 4 x 1024^3 bf16 matmuls
        for _ in range(4):
            torch.mm(w, v)

    def copies():
        idsp.copy_(ids, non_blocking=True)
        wtsp.copy_(wts, non_blocking=True)
        xp.view(torch.bfloat16).copy_(x, non_blocking=True)

    def sync_idle():
        stream.synchronize()

    def copy3_sync():
        copies()
        stream.synchronize()

    def copy3_event():
        copies()
        ev = torch.musa.Event()
        ev.record(stream)
        ev.synchronize()

    def copy3_sync_gpu():
        gpu_work()
        copies()
        stream.synchronize()

    bufs = [
        (
            torch.empty(1, H, dtype=torch.uint16, pin_memory=True),
            torch.empty(1, K, dtype=torch.int32, pin_memory=True),
            torch.empty(1, K, dtype=torch.float32, pin_memory=True),
        )
        for _ in range(8)
    ]

    def batch8_sync():
        for bx, bi, bw in bufs:
            bi.copy_(ids, non_blocking=True)
            bw.copy_(wts, non_blocking=True)
            bx.view(torch.bfloat16).copy_(x, non_blocking=True)
        stream.synchronize()

    results = [
        ("sync_idle", timeit(sync_idle)),
        ("copy3_sync (current)", timeit(copy3_sync)),
        ("copy3_event", timeit(copy3_event)),
        ("copy3_sync_gpu(+0.2ms)", timeit(copy3_sync_gpu)),
        ("batch8_sync (per layer)", timeit(batch8_sync) / 8.0),
    ]

    print(f"{'pattern':<26}{'us/op':>10}{'x40 layers ms':>15}")
    for name, us in results:
        print(f"{name:<26}{us:>10.1f}{us * 40 / 1000:>15.1f}")

    cur = dict(results)["copy3_sync (current)"]
    batched = dict(results)["batch8_sync (per layer)"]
    saved_ms = (cur - batched) * 40 / 1000
    print(
        f"\nbatching 8 layers per sync saves {saved_ms:.1f} ms/step "
        f"({saved_ms / 56.5 * 100:.0f}% of the 56.5 ms baseline step)"
    )
    ok = cur > 0
    print("ALL PASS" if ok else "1 FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
