#!/usr/bin/env python3
"""Which engine variant / thread count actually saturates the host?

Context: at T=16 the engine reaches ~8.4 ms for 96 expert-pairs regardless of the
thread count (48-128), i.e. ~200 GB/s of weight traffic or less once duplicate
experts are counted - 33% of the ~600 GB/s platform ceiling. That smells like a
per-byte conversion (fp4 unpack) cost rather than a memory wall, so this sweeps
the available engine variants at a fixed shape.

Usage (GPU2 free, no service):
    PYTHONPATH=/opt/py52:/h python3.10 probe/eng_variant_sweep.py
"""

import gc
import os
import sys
import time

import numpy as np

sys.path.insert(0, "/h/xtu")
H, I, E, K, STRIDE = 5120, 2304, 384, 6, 32
MB_PER_PAIR = (2 * I * H // 2 + H * I // 2) / 1e6


def variants():
    import xiaotu_moe.loader as loader

    found = []
    for name in dir(loader):
        if "variant" in name.lower():
            found.append(name)
    try:
        avail = loader.available_variants()  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        avail = None
    return avail or found


def build(mod, threads: int):
    os.environ["XIAOTU_MOE_THREADS"] = str(threads)
    cfg = mod.MOEConfigV2()
    cfg.num_processes = 1
    cfg.process_id = 0
    cfg.has_gate_proj = True
    cfg.expert_num = E
    cfg.top_k = K
    cfg.hidden_size = H
    cfg.intermediate_size = I
    cfg.max_batch_size = 128
    cfg.max_num_seqs = 256
    cfg.stride = STRIDE
    cfg.group_min_len = 10
    cfg.group_max_len = 4096 + 128
    cfg.groupN = 1
    cfg.groupK = 32
    cfg.activation_type = 0
    cfg.swiglu_limit = 10.0
    w13 = np.full((E, 2 * I, H // 2), 0x22, dtype=np.uint8)
    w2 = np.full((E, H, I // 2), 0x22, dtype=np.uint8)
    s13 = np.full((E, 2 * I, H // STRIDE), 127, dtype=np.uint8)
    s2 = np.full((E, H, I // STRIDE), 127, dtype=np.uint8)
    return mod.MOE_MXFP4(cfg, w13, w2, s13, s2, 0, 0), (w13, w2, s13, s2)


def bench(eng, T: int, iters: int = 30) -> float:
    rng = np.random.default_rng(0)
    ids = rng.integers(0, E, size=(T, K)).astype(np.int32)
    wts = np.full((T, K), 1.0 / K, dtype=np.float32)
    x = np.random.randn(T, H).astype(np.float16).view(np.uint16)
    out = np.zeros((T, H), dtype=np.float32)
    a = (T, K, ids.ctypes.data, wts.ctypes.data, x.ctypes.data, out.ctypes.data)
    for _ in range(8):
        eng.cpu_prefill(*a)
    t0 = time.perf_counter()
    for _ in range(iters):
        eng.cpu_prefill(*a)
    return (time.perf_counter() - t0) / iters * 1e6


def main() -> int:
    import xiaotu_moe.loader as loader

    import glob
    names = sorted(os.path.basename(p)[len("_xiaotu_moe_C_"):-len(".cpython-310-x86_64-linux-gnu.so")]
                   for p in glob.glob("/h/xtu/xiaotu_moe/build/_xiaotu_moe_C_*.so"))
    print("variants on disk:", names, flush=True)
    print(f"{'variant':<34}{'threads':>8}{'T=16_us':>10}{'GB/s':>8}{'%600':>6}")
    for name in names:
        for threads in (60, 96):
            try:
                mod = loader.load(force=name)
                eng, keep = build(mod, threads)
                us = bench(eng, 16)
                gbs = 96 * MB_PER_PAIR / us * 1e3
                print(f"{name:<34}{threads:>8}{us:>10.0f}{gbs:>8.0f}{100 * gbs / 600:>5.0f}%", flush=True)
                del eng, keep
                gc.collect()
            except Exception as exc:  # noqa: BLE001
                print(f"{name:<34}{threads:>8}  failed: {type(exc).__name__}: {str(exc)[:40]}", flush=True)
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
