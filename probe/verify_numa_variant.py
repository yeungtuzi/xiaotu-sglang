#!/usr/bin/env python3
"""Verify rel < 1e-6 parity and fresh-subprocess A/B speedup of opt-in avx512_bf16_vbmi_mr4nr4_numa."""
import json
import os
import subprocess
import sys
import time


def worker_dump_and_bench():
    import numpy as np
    import torch

    if "/h/xtu" not in sys.path:
        sys.path.insert(0, "/h/xtu")
    import xiaotu_moe as xm

    cfg = xm.MOEConfigV2()
    E, H, I = 384, 5120, 2304
    cfg.num_processes = 1
    cfg.process_id = 0
    cfg.gpu_id = 0
    cfg.has_gate_proj = True
    cfg.expert_num = E
    cfg.top_k = 6
    cfg.hidden_size = H
    cfg.intermediate_size = I
    cfg.max_batch_size = 64
    cfg.max_num_seqs = 256
    cfg.stride = 32
    cfg.group_min_len = 10
    cfg.group_max_len = 4224
    cfg.groupN = 1
    cfg.groupK = 32
    cfg.activation_type = 0
    cfg.swiglu_limit = 10.0

    rng = np.random.default_rng(7)
    w13 = rng.integers(0, 256, size=(E, 2 * I, H // 2), dtype=np.uint8)
    w2 = rng.integers(0, 256, size=(E, H, I // 2), dtype=np.uint8)
    s13 = rng.integers(115, 130, size=(E, 2 * I, H // 32), dtype=np.uint8)
    s2 = rng.integers(115, 130, size=(E, H, I // 32), dtype=np.uint8)
    eng = xm.MOE_MXFP4(cfg, w13, w2, s13, s2, 0, 0)

    K = 6
    x_np = rng.normal(0.0, 0.5, size=(6, H)).astype(np.float32)
    x_bf = torch.from_numpy(x_np).to(torch.bfloat16).view(torch.uint16).contiguous()
    out_buf = torch.empty((6, H), dtype=torch.float32)
    ids_buf = torch.empty((6, K), dtype=torch.int32)
    wts_buf = torch.empty((6, K), dtype=torch.float32)

    dump_path = os.environ.get("DUMP_PATH")
    dumps = {}
    stats = {"variant": xm.__variant__}

    for T in (1, 4, 6):
        for K_miss in (1, 2, 3, 6):
            ids = torch.full((T, K), -1, dtype=torch.int32)
            wts = torch.zeros((T, K), dtype=torch.float32)
            for t in range(T):
                for j in range(K_miss):
                    ids[t, j] = (t * 17 + j * 29 + 3) % E
                    wts[t, j] = 1.0 / K_miss
            ids_buf[:T].copy_(ids)
            wts_buf[:T].copy_(wts)

            eng.cpu_prefill(T, K, int(ids_buf.data_ptr()), int(wts_buf.data_ptr()), int(x_bf.data_ptr()), int(out_buf.data_ptr()))
            if dump_path:
                dumps[f"T{T}_K{K_miss}"] = out_buf[:T].clone().numpy()

            for _ in range(5):
                eng.cpu_prefill(T, K, int(ids_buf.data_ptr()), int(wts_buf.data_ptr()), int(x_bf.data_ptr()), int(out_buf.data_ptr()))
            times = []
            for _ in range(40):
                t0 = time.perf_counter()
                eng.cpu_prefill(T, K, int(ids_buf.data_ptr()), int(wts_buf.data_ptr()), int(x_bf.data_ptr()), int(out_buf.data_ptr()))
                times.append(time.perf_counter() - t0)
            times.sort()
            stats[f"T{T}_K{K_miss}"] = round(times[len(times) // 2] * 1e3, 4)

    if dump_path:
        np.savez(dump_path, **dumps)
    print("RESULT_JSON=" + json.dumps(stats), flush=True)


def run_one(variant: str, dump_path: str | None = None):
    env = os.environ.copy()
    env.update({
        "XIAOTU_MOE_THREADS": "128",
        "XIAOTU_MOE_SHARD_HUGEPAGE": "1",
        "XIAOTU_MOE_C_WLIMIT": "0",
        "XIAOTU_MOE_SPIN_IDLE_US": "2000",
        "XIAOTU_MOE_VARIANT": variant,
    })
    if dump_path:
        env["DUMP_PATH"] = dump_path
    else:
        env.pop("DUMP_PATH", None)
    p = subprocess.run([sys.executable, __file__, "--worker"], env=env, capture_output=True, text=True, check=True)
    for ln in p.stdout.splitlines():
        if ln.startswith("RESULT_JSON="):
            return json.loads(ln[len("RESULT_JSON="):])
    raise RuntimeError(p.stdout + p.stderr)


def main():
    import numpy as np

    r_vbmi = run_one("avx512_bf16_vbmi", "/tmp/ref_vbmi.npz")
    r_mr4  = run_one("avx512_bf16_vbmi_mr4nr4", "/tmp/ref_mr4.npz")
    r_numa = run_one("avx512_bf16_vbmi_mr4nr4_numa", "/tmp/ref_numa.npz")

    d_v = np.load("/tmp/ref_vbmi.npz")
    d_n = np.load("/tmp/ref_numa.npz")
    max_rel = 0.0
    for k in d_v.files:
        ref = d_v[k]
        got = d_n[k]
        rel = float(np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-8))
        max_rel = max(max_rel, rel)
        assert rel < 1e-6, f"parity fail {k}: rel={rel}"
    print(f"PARITY PASS: max rel vs stock avx512_bf16_vbmi = {max_rel:.3e} (< 1e-6)", flush=True)

    for label, res in [("vbmi_stock", r_vbmi), ("mr4nr4_stock", r_mr4), ("mr4nr4_numa", r_numa)]:
        cols = " | ".join(f"T{T}/K{K}={res[f'T{T}_K{K}']:.3f}" for T in (1, 4, 6) for K in (1, 2, 3, 6))
        print(f"  {label:<14} | {cols}", flush=True)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        worker_dump_and_bench()
    else:
        main()
