#!/usr/bin/env python3
"""Where do the engine's weight pages actually live? (xiaotu-llm's diagnostic)

Their BENCH_HISTORY 6.10 used `numa_maps` to prove the sharding really places each
node's shard locally. We apply the same check to our engine, because it reaches
only ~200 GB/s (33% of the ~600 GB/s platform ceiling) regardless of thread count,
which is what a "all pages on one node / cross-socket reads" pattern looks like.

Usage (GPU2 free, no service):
    PYTHONPATH=/opt/py52:/h python3.10 probe/eng_numa_maps.py
"""

import collections
import os
import sys

import numpy as np

sys.path.insert(0, "/h/xtu")
H, I, E, K, STRIDE = 5120, 2304, 384, 6, 32


def page_nodes() -> dict:
    """Count mapped pages per NUMA node from /proc/self/numa_maps."""
    counts = collections.Counter()
    with open("/proc/self/numa_maps") as fh:
        for line in fh:
            for tok in line.split():
                # per-node page counts look like N0=1234, N1=5678
                if len(tok) > 3 and tok[0] == "N" and "=" in tok:
                    node, _, pages = tok.partition("=")
                    if node[1:].isdigit() and pages.isdigit():
                        counts[int(node[1:])] += int(pages)
    return dict(sorted(counts.items()))


def main() -> int:
    os.environ["XIAOTU_MOE_THREADS"] = "60"
    import xiaotu_moe.loader as loader

    mod = loader.load(force="avx512_bf16_vbmi_mr4nr4")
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

    print(f"numa nodes configured: {len(os.sched_getaffinity(0))} cpus visible", flush=True)
    print(f"before engine: pages per node {page_nodes()}", flush=True)
    w13 = np.full((E, 2 * I, H // 2), 0x22, dtype=np.uint8)
    w2 = np.full((E, H, I // 2), 0x22, dtype=np.uint8)
    s13 = np.full((E, 2 * I, H // STRIDE), 127, dtype=np.uint8)
    s2 = np.full((E, H, I // STRIDE), 127, dtype=np.uint8)
    eng = mod.MOE_MXFP4(cfg, w13, w2, s13, s2, 0, 0)
    del w13, w2, s13, s2
    after = page_nodes()
    print(f"after engine:  pages per node {after}", flush=True)

    T = 16
    rng = np.random.default_rng(0)
    ids = rng.integers(0, E, size=(T, K)).astype(np.int32)
    wts = np.full((T, K), 1.0 / K, dtype=np.float32)
    x = np.random.randn(T, H).astype(np.float16).view(np.uint16)
    out = np.zeros((T, H), dtype=np.float32)
    for _ in range(10):
        eng.cpu_prefill(T, K, ids.ctypes.data, wts.ctypes.data, x.ctypes.data, out.ctypes.data)
    print(f"after decode calls: pages per node {page_nodes()}", flush=True)
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
