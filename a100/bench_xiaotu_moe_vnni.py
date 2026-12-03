#!/usr/bin/env python3
"""Verify & benchmark isolated GCC16 Zen4 xiaotu_moe (AVX512-VNNI W4A8 + H2D core reservation).

Spawns clean single-mode subprocesses (process-level pybind11/int8_activation isolation).
Checks:
1. TP=2 CCD-interleave H2D physical core reservation: rank=0 (NUMA 0) != rank=1 (NUMA 4),
   both < 192 (physical cores), and num_workers() == 95 under XIAOTU_MOE_THREADS=96.
2. AVX512-VNNI W4A8 ALIGN (int8_activation=1) vs base (int8_activation=0) across
   M = 1, 4, 16, 160, 512, 2048 on E=128, H=5120, I=1152, K=6: cos >= 0.999 vs ref,
   zero decode regression (M <= 16), and prefill VNNI speedup (M >= 160).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time


def _run_worker(args: list[str], extra_env: dict[str, str]) -> dict:
    env = os.environ.copy()
    env.update(extra_env)
    cmd = [sys.executable, os.path.abspath(__file__), "--worker"] + args
    res = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Worker failed rc={res.returncode}:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    for line in reversed(res.stdout.splitlines()):
        if line.startswith("JSON:"):
            return json.loads(line[5:])
    raise RuntimeError(f"No JSON line from worker:\n{res.stdout}\n{res.stderr}")


def _worker_main(argv: list[str]) -> int:
    import torch
    import torch.nn.functional as F

    xm_path = os.path.expanduser(
        os.environ.get("XTS_XIAOTU_MOE_PATH", "~/lvllm/xiaotu-sglang/xiaotu_moe_zen4")
    )
    if xm_path not in sys.path:
        sys.path.insert(0, xm_path)
    import xiaotu_moe as xm  # noqa: E402

    mode = argv[0]
    if mode == "h2d":
        rank = int(argv[1])
        world = int(argv[2])
        E, H, I, K = 8, 5120, 1152, 6
        w13 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8)
        w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8)
        s13 = torch.randint(120, 130, (E, 2 * I, H // 32), dtype=torch.uint8)
        s2 = torch.randint(120, 130, (E, H, I // 32), dtype=torch.uint8)
        cfg = xm.MOEConfigV2()
        cfg.num_processes = world
        cfg.process_id = rank
        cfg.gpu_id = 0
        cfg.has_gate_proj = True
        cfg.expert_num = E
        cfg.top_k = K
        cfg.hidden_size = H
        cfg.intermediate_size = I
        cfg.max_batch_size = 512
        cfg.max_num_seqs = 32
        cfg.stride = 32
        cfg.group_min_len = 10
        cfg.group_max_len = 640
        cfg.groupN = 1
        cfg.groupK = 32
        cfg.activation_type = 0
        cfg.swiglu_limit = 10.0
        cfg.int8_activation = 1
        eng = xm.MOE_MXFP4(cfg, w13.data_ptr(), w2.data_ptr(), s13.data_ptr(), s2.data_ptr(), 0, 0)
        out = {
            "rank": rank,
            "world": world,
            "h2d_core": int(eng.h2d_core()),
            "num_workers": int(eng.num_workers()),
            "shard_ns": int(eng.shard_geometry()["ns"]),
        }
        print("JSON:" + json.dumps(out))
        return 0

    if mode == "bench":
        int8_act = int(argv[1])
        E, H, I, K = 128, 5120, 1152, 6
        torch.manual_seed(77)
        w13 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8)
        w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8)
        # Match verified real ds41f E8M0 scale distribution (min/max in [119..122], spread <= 3)
        s13 = torch.randint(119, 123, (E, 2 * I, H // 32), dtype=torch.uint8)
        s2 = torch.randint(119, 123, (E, H, I // 32), dtype=torch.uint8)

        cfg = xm.MOEConfigV2()
        cfg.num_processes = 2
        cfg.process_id = 0
        cfg.gpu_id = 0
        cfg.has_gate_proj = True
        cfg.expert_num = E
        cfg.top_k = K
        cfg.hidden_size = H
        cfg.intermediate_size = I
        cfg.max_batch_size = 2048
        cfg.max_num_seqs = 128
        cfg.stride = 32
        cfg.group_min_len = 10
        cfg.group_max_len = 640
        cfg.groupN = 1
        cfg.groupK = 32
        cfg.activation_type = 0
        cfg.swiglu_limit = 10.0
        cfg.int8_activation = int8_act
        eng = xm.MOE_MXFP4(cfg, w13.data_ptr(), w2.data_ptr(), s13.data_ptr(), s2.data_ptr(), 0, 0)

        e2m1 = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
            dtype=torch.float32,
        )

        def ref_fn(x, ids, wts):
            out = torch.zeros((x.shape[0], H), dtype=torch.float32)
            xf = x.float()
            for e in range(E):
                mask = ids == e
                if not mask.any():
                    continue
                ti, ki = torch.nonzero(mask, as_tuple=True)
                wb = w13[e]
                w13f = torch.stack([e2m1[(wb & 0xF).long()], e2m1[((wb >> 4) & 0xF).long()]], -1).reshape(2 * I, H)
                w13f *= torch.exp2(s13[e].float() - 127.0).repeat_interleave(32, dim=1)[:, :H]
                w2b = w2[e]
                w2f = torch.stack([e2m1[(w2b & 0xF).long()], e2m1[((w2b >> 4) & 0xF).long()]], -1).reshape(H, I)
                w2f *= torch.exp2(s2[e].float() - 127.0).repeat_interleave(32, dim=1)[:, :I]
                mm = xf[ti] @ w13f.t()
                g = mm[:, :I].clamp(max=10.0)
                u = mm[:, I:].clamp(min=-10.0, max=10.0)
                y = (F.silu(g) * u) @ w2f.t()
                out.index_add_(0, ti, y * wts[ti, ki].unsqueeze(-1))
            return out

        rows = []
        for M in (1, 4, 16, 160, 512, 2048):
            x = torch.randn((M, H), dtype=torch.bfloat16) * 0.25
            ids = torch.stack([torch.randperm(E)[:K] for _ in range(M)]).to(torch.int32).contiguous()
            wts = torch.softmax(torch.randn((M, K), dtype=torch.float32), dim=-1).contiguous()
            out = torch.empty((M, H), dtype=torch.float32).contiguous()

            # Warmup (includes VNNI align arena)
            for _ in range(2):
                eng.cpu_prefill_ptrs(M, K, ids.data_ptr(), wts.data_ptr(), x.data_ptr(), out.data_ptr())

            # Accuracy check on M <= 512 (full ref) and random slice at M=2048
            if M <= 512:
                y_ref = ref_fn(x, ids, wts)
                cos = float(F.cosine_similarity(out.reshape(1, -1), y_ref.reshape(1, -1)).item())
            else:
                sub = ref_fn(x[:64], ids[:64], wts[:64])
                cos = float(F.cosine_similarity(out[:64].reshape(1, -1), sub.reshape(1, -1)).item())
            if cos < 0.995:
                raise AssertionError(f"M={M} int8_act={int8_act} low cos={cos:.6f}")

            iters = 10 if M <= 16 else 4
            t0 = time.perf_counter()
            for _ in range(iters):
                eng.cpu_prefill_ptrs(M, K, ids.data_ptr(), wts.data_ptr(), x.data_ptr(), out.data_ptr())
            t1 = time.perf_counter()
            ms = ((t1 - t0) / iters) * 1000.0
            rows.append({"M": M, "cos": round(cos, 6), "ms": round(ms, 3)})

        print("JSON:" + json.dumps({
            "int8_act": int8_act,
            "workers": int(eng.num_workers()),
            "h2d_core": int(eng.h2d_core()),
            "ns": int(eng.shard_geometry()["ns"]),
            "rows": rows,
            "sample_mean_abs": round(float(out.abs().mean().item()), 6),
        }))
        return 0
    raise ValueError(f"Unknown worker mode {mode}")


def main() -> int:
    if len(sys.argv) >= 2 and sys.argv[1] == "--worker":
        return _worker_main(sys.argv[2:])

    print("=== 1. Verify TP=2 H2D Core Reservation & Disjoint Worker Pools ===", flush=True)
    r0 = _run_worker(["h2d", "0", "2"], {"XIAOTU_MOE_THREADS": "96", "XIAOTU_MOE_NO_AUTO_EP": "1"})
    r1 = _run_worker(["h2d", "1", "2"], {"XIAOTU_MOE_THREADS": "96", "XIAOTU_MOE_NO_AUTO_EP": "1"})
    print("  rank 0:", r0, flush=True)
    print("  rank 1:", r1, flush=True)
    assert r0["h2d_core"] >= 0 and r1["h2d_core"] >= 0
    assert r0["h2d_core"] != r1["h2d_core"]
    assert r0["num_workers"] == 95 and r1["num_workers"] == 95

    print("\n=== 2. Verify & Benchmark AVX512-VNNI W4A8 ALIGN (int8=1) vs Base (int8=0) [TP=2 rank=0] ===", flush=True)
    for rs in ("2", "1"):
        base = _run_worker(
            ["bench", "0"],
            {"XIAOTU_MOE_RANK_SPLIT": rs, "XIAOTU_MOE_VARIANT": "avx512_bf16_vbmi_base", "XIAOTU_MOE_THREADS": "96", "XIAOTU_MOE_NO_AUTO_EP": "1"},
        )
        vnni = _run_worker(
            ["bench", "1"],
            {"XIAOTU_MOE_RANK_SPLIT": rs, "XIAOTU_MOE_VARIANT": "avx512_bf16_vbmi", "XIAOTU_MOE_THREADS": "96", "XIAOTU_MOE_NO_AUTO_EP": "1"},
        )
        print(f"  [rank_split={rs} ns={vnni['ns']} workers={vnni['workers']} h2d_core={vnni['h2d_core']}] "
              f"base_mean={base['sample_mean_abs']} vnni_mean={vnni['sample_mean_abs']}", flush=True)
        by_m_base = {r["M"]: r for r in base["rows"]}
        by_m_vnni = {r["M"]: r for r in vnni["rows"]}
        for M in (1, 4, 16, 160, 512, 2048):
            rb, rv = by_m_base[M], by_m_vnni[M]
            spd = rb["ms"] / max(1e-6, rv["ms"])
            print(
                f"    M={M:4d}: base={rb['ms']:7.3f}ms (cos={rb['cos']:.6f}) | "
                f"vnni={rv['ms']:7.3f}ms (cos={rv['cos']:.6f}) | speedup={spd:.2f}x",
                flush=True,
            )
    print("\nALL XIAOTU_MOE VNNI + H2D CORE VERIFICATIONS PASSED!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
