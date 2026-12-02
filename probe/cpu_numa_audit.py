#!/usr/bin/env python3
"""Step 4: Fresh-subprocess CPU NUMA MoE audit across threads, hugepage, wlimit, spin_us, and variants."""
import json
import os
import subprocess
import sys
import time


def worker_main():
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
    cfg.group_max_len = 4096 + 128
    cfg.groupN = 1
    cfg.groupK = 32
    cfg.activation_type = 0
    cfg.swiglu_limit = 10.0

    # Deterministic packed MXFP4 uint8 weights + uint8 E8M0 scales (matches qfnmx_cpu_moe)
    rng = np.random.default_rng(7)
    w13 = rng.integers(0, 256, size=(E, 2 * I, H // 2), dtype=np.uint8)
    w2 = rng.integers(0, 256, size=(E, H, I // 2), dtype=np.uint8)
    s13 = rng.integers(115, 130, size=(E, 2 * I, H // 32), dtype=np.uint8)
    s2 = rng.integers(115, 130, size=(E, H, I // 32), dtype=np.uint8)

    eng = xm.MOE_MXFP4(cfg, w13, w2, s13, s2, 0, 0)

    K = 6
    T_MAX = 6
    ids_buf = torch.empty((T_MAX, K), dtype=torch.int32)
    wts_buf = torch.empty((T_MAX, K), dtype=torch.float32)
    x_buf = torch.randint(-1000, 1000, (T_MAX, H), dtype=torch.int16).view(torch.uint16)
    out_buf = torch.empty((T_MAX, H), dtype=torch.float32)

    results = {"variant": xm.__variant__}
    for T in (1, 4, 6):
        for K_miss in (1, 2, 3, 6):
            ids = torch.full((T, K), -1, dtype=torch.int32)
            wts = torch.zeros((T, K), dtype=torch.float32)
            for t in range(T):
                for j in range(K_miss):
                    ids[t, j] = (t * 7 + j * 13) % E
                    wts[t, j] = 1.0 / K
            ids_buf[:T].copy_(ids)
            wts_buf[:T].copy_(wts)

            for _ in range(5):
                eng.cpu_prefill(T, K, int(ids_buf.data_ptr()), int(wts_buf.data_ptr()), int(x_buf.data_ptr()), int(out_buf.data_ptr()))
            times = []
            for _ in range(30):
                t0 = time.perf_counter()
                eng.cpu_prefill(T, K, int(ids_buf.data_ptr()), int(wts_buf.data_ptr()), int(x_buf.data_ptr()), int(out_buf.data_ptr()))
                times.append(time.perf_counter() - t0)
            times.sort()
            med_ms = times[len(times) // 2] * 1e3
            p20_ms = times[max(0, len(times) // 5)] * 1e3
            results[f"T{T}_K{K_miss}"] = (round(p20_ms, 4), round(med_ms, 4))
    print("RESULT_JSON=" + json.dumps(results), flush=True)


def run_cfg(tag: str, env_patch: dict):
    env = os.environ.copy()
    env.update(env_patch)
    cmd = [sys.executable, __file__, "--worker"]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    res = None
    for ln in p.stdout.splitlines():
        if ln.startswith("RESULT_JSON="):
            res = json.loads(ln[len("RESULT_JSON="):])
    if res is None:
        print(f"FAIL [{tag}] rc={p.returncode}: {p.stdout[-400:]} {p.stderr[-400:]}", flush=True)
        return None
    if env_patch.get("XIAOTU_MOE_SHARD_DIAG") == "1":
        for ln in (p.stdout + "\n" + p.stderr).splitlines():
            if any(k in ln.lower() for k in ("shard", "numa", "pin", "pool", "thread", "huge", "sock", "wlimit")):
                print("  DIAG:", ln, flush=True)
    row = " | ".join(
        f"T{T}/K{K}={res[f'T{T}_K{K}'][1]:.3f}"
        for T in (1, 4, 6) for K in (1, 3, 6)
    )
    print(f"{tag:<42} [{res['variant']}] | {row}", flush=True)
    return res


def main():
    base_env = {
        "XIAOTU_MOE_THREADS": "128",
        "XIAOTU_MOE_SHARD_HUGEPAGE": "1",
        "XIAOTU_MOE_C_WLIMIT": "0",
        "XIAOTU_MOE_SPIN_IDLE_US": "5000",
    }
    print("=== 0. DIAGNOSTIC RUN (XIAOTU_MOE_SHARD_DIAG=1) ===", flush=True)
    run_cfg("diag_default", {**base_env, "XIAOTU_MOE_SHARD_DIAG": "1"})

    print("\n=== 1. THREADS SWEEP ===", flush=True)
    for th in ("64", "96", "112", "128"):
        run_cfg(f"threads={th}", {**base_env, "XIAOTU_MOE_THREADS": th})

    print("\n=== 2. HUGEPAGE / C_WLIMIT / SPIN_IDLE_US SWEEP ===", flush=True)
    for hp in ("0", "1"):
        for wl in ("0", "1", "2"):
            run_cfg(f"hp={hp} c_wlimit={wl}", {**base_env, "XIAOTU_MOE_SHARD_HUGEPAGE": hp, "XIAOTU_MOE_C_WLIMIT": wl})
    for sp in ("2000", "5000", "20000"):
        run_cfg(f"spin_us={sp}", {**base_env, "XIAOTU_MOE_SPIN_IDLE_US": sp})

    print("\n=== 3. EXISTING BUILD VARIANTS ===", flush=True)
    for var in ("avx512_bf16_vbmi", "avx512_bf16_vbmi_mr4nr4", "avx512_bf16_vbmi_pf32", "avx512_bf16_vbmi_pf64"):
        run_cfg(f"variant={var}", {**base_env, "XIAOTU_MOE_VARIANT": var})


if __name__ == "__main__":
    if "--worker" in sys.argv:
        worker_main()
    else:
        main()
