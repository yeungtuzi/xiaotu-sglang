#!/usr/bin/env python3
"""Step 3 verification on GPU2 (real layers.0 FP4 checkpoint weights):
1. Verify VRAM per hot slot == 35.4 +- 1.0 MiB.
2. Verify _engine_decode with HOT_POOL_V3=1 matches pure-PyTorch FP4 reference
   (cos >= 0.9999) with two-input write-verify at T=1, 4, 6 for 0%, 50%, 100% hits,
   and handles both int64/int32 ids and float32/bfloat16 weights.
3. Measure _engine_decode wall-clock at T=1, 4, 6 for 0%, 50%, 100% hits + n_miss=0 skip.
"""
import json
import sys
import time
import torch
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, "/h/sglang-qsa/python")
import sglang.srt.layers.moe.qfnmx_cpu_moe as qcm
import sglang.srt.layers.moe.hot_expert_pool as hep

_OVERRIDES = {
    "CPU_ENGINE": "1",
    "HOT_EXPERTS_ACTIVE": "1",
    "HOT_POOL_V3": "1",
    "HOT_EXPERTS_PER_LAYER": "16",
    "HOT_EXPERTS_MAX_T": "32",
    "HOT_EXPERTS_WINDOW": "64",
    "HOT_EXPERTS_TABLE": "/h/probe/hot_multi.xtup",
    "HOT_EXPERTS_BUDGET": "640",
    "HOT_GPU_ONLY": "0",
    "HOT_STATS": "0",
    "SWIGLU_CLAMP": "1",
    "HOT_CAPTURE_PATH": "",
    "HOT_CAPTURE_FLUSH": "0",
    "ENG_VERIFY": "0",
    "DECODE_TIMING": "0",
    "DECODE_LAYER_SYNC": "0",
    "OVERLAP_SHARED_EXPERTS": "0",
}

qcm._env = lambda name, default="0": _OVERRIDES.get(name, default)


class DummyLayer:
    def __init__(self, w13, w2, s13, s2):
        self.w13_weight = w13
        self.w2_weight = w2
        self.w13_weight_scale_inv = s13
        self.w2_weight_scale_inv = s2
        self.layer_id = 0
        self.swiglu_clamp_limit = 10.0


class DummyTopK:
    def __init__(self, topk_ids, topk_weights):
        self.topk_ids = topk_ids
        self.topk_weights = topk_weights


def ref_moe_fp4(x_gpu, topk_ids, topk_wts, layer):
    x_c = x_gpu.detach().cpu().float()
    ids_c = topk_ids.detach().cpu().long()
    wts_c = topk_wts.detach().cpu().float()
    T, H = x_c.shape
    K = ids_c.shape[1]
    out = torch.zeros((T, H), dtype=torch.float32)
    lim = 10.0
    for t in range(T):
        for k in range(K):
            e = int(ids_c[t, k])
            if e < 0:
                continue
            w13 = qcm._materialize(layer.w13_weight[e], layer.w13_weight_scale_inv[e]).float()
            w2 = qcm._materialize(layer.w2_weight[e], layer.w2_weight_scale_inv[e]).float()
            gu = x_c[t] @ w13.t()
            I = w13.shape[0] // 2
            g = gu[:I].clamp(max=lim)
            u = gu[I:].clamp(-lim, lim)
            out[t] += float(wts_c[t, k]) * ((F.silu(g) * u) @ w2.t())
    return out


def wall_best(fn, iters=12):
    for _ in range(3):
        fn()
    torch.musa.synchronize()
    best = 1e9
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.musa.synchronize()
        best = min(best, time.perf_counter() - t0)
    return best


def main():
    torch.musa.set_device(0)
    dev = torch.device("musa", 0)
    base = "/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017"
    wm = json.load(open(f"{base}/model.safetensors.index.json"))["weight_map"]

    E_FULL, H, I, K = 384, 5120, 2304, 6
    # Read real hot experts + misses for layers.0 cleanly (up to 24 unique real experts, then tile across E=384)
    n_unique = 24
    real_w13 = torch.empty((n_unique, 2 * I, H // 2), dtype=torch.int8)
    real_w2 = torch.empty((n_unique, H, I // 2), dtype=torch.int8)
    real_s13 = torch.empty((n_unique, 2 * I, H // 32), dtype=torch.uint8)
    real_s2 = torch.empty((n_unique, H, I // 32), dtype=torch.uint8)

    open_files = {}
    def get_t(key):
        fn = wm[key]
        if fn not in open_files:
            open_files[fn] = safe_open(f"{base}/{fn}", framework="pt", device="cpu")
        return open_files[fn].get_tensor(key)

    for e in range(n_unique):
        p = f"layers.0.ffn.experts.{e}"
        w1 = get_t(f"{p}.w1.weight")
        w3 = get_t(f"{p}.w3.weight")
        w2 = get_t(f"{p}.w2.weight")
        s1 = get_t(f"{p}.w1.scale").view(torch.uint8)
        s3 = get_t(f"{p}.w3.scale").view(torch.uint8)
        s2 = get_t(f"{p}.w2.scale").view(torch.uint8)
        real_w13[e] = torch.cat([w1, w3], dim=0)
        real_s13[e] = torch.cat([s1, s3], dim=0)
        real_w2[e] = w2
        real_s2[e] = s2
    open_files.clear()

    idx_map = torch.arange(E_FULL) % n_unique
    w13_full = real_w13[idx_map].contiguous()
    w2_full = real_w2[idx_map].contiguous()
    s13_full = real_s13[idx_map].contiguous()
    s2_full = real_s2[idx_map].contiguous()

    layer = DummyLayer(w13_full, w2_full, s13_full, s2_full)

    print("=== 1. BUILD CPU ENGINE & VERIFY HOT POOL VRAM/SLOT ===", flush=True)
    torch.musa.synchronize()
    mem_before = torch.musa.memory_allocated(dev)
    pool = qcm._get_hot_pool(layer, 0, dev, H, I)
    assert pool is not None, "pool failed to initialize!"
    torch.musa.synchronize()
    mem_after = torch.musa.memory_allocated(dev)
    n_slots = int(pool.S)
    slot_bytes = sum(t.numel() * t.element_size() for t in (pool.w13_fp8, pool.w2_fp8, pool.s13, pool.s2))
    exact_mib_per_slot = slot_bytes / (1024 * 1024) / n_slots
    mib_per_slot = (mem_after - mem_before) / (1024 * 1024) / n_slots
    hot_set = [e for e, s in enumerate(pool.slot_of_expert) if s >= 0]
    cold_set = [e for e, s in enumerate(pool.slot_of_expert) if s < 0]
    assert len(hot_set) >= 6 and len(cold_set) >= 6, f"need >=6 hot & cold, got {len(hot_set)}, {len(cold_set)}"
    print(f"  Hot pool initialized: slots={n_slots} tensor_vram={slot_bytes/(1024*1024):.1f} MiB "
          f"({exact_mib_per_slot:.2f} MiB/slot, target=35.4+-1.0 MiB) total_alloc_delta={(mem_after - mem_before)/(1024*1024):.1f} MiB", flush=True)
    assert 34.4 <= exact_mib_per_slot <= 36.4, f"VRAM/slot {exact_mib_per_slot:.2f} out of range!"

    # Build routing matrices for 0%, 50%, 100% hit
    print("\n=== 2. PARITY & TWO-INPUT WRITE-VERIFY (T=1,4,6 at 0%/50%/100% hit) ===", flush=True)
    g = torch.Generator(device="cpu").manual_seed(42)
    # Trigger engine build once via small dummy call
    _x_init = torch.randn((1, H), dtype=torch.bfloat16, device=dev)
    _out_init = torch.empty_like(_x_init)
    qcm._engine_decode(layer, _x_init, DummyTopK(torch.tensor([cold_set[:K]], device=dev), torch.full((1, K), 1.0/K, device=dev)), out=_out_init)
    torch.musa.synchronize()
    eng = qcm._ENGINES[0]

    for dtype_id, dtype_wt in [(torch.int64, torch.float32), (torch.int32, torch.bfloat16)]:
        for hit_mode, row_eids in [
            ("100%_hit", hot_set[:6]),
            ("50%_hit",  hot_set[:3] + cold_set[:3]),
            ("0%_hit",   cold_set[:6]),
        ]:
            for T in (1, 4, 6):
                ids_t = torch.tensor([row_eids for _ in range(T)], dtype=dtype_id, device=dev)
                wts_t = (torch.arange(1, K + 1, dtype=torch.float32).unsqueeze(0).expand(T, K) / sum(range(1, K + 1))).to(dtype=dtype_wt).to(dev)
                x1 = torch.randn((T, H), generator=g, dtype=torch.bfloat16).to(dev)
                x2 = torch.randn((T, H), generator=g, dtype=torch.bfloat16).to(dev)
                o1 = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
                o2 = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
                qcm._engine_decode(layer, x1, DummyTopK(ids_t, wts_t), out=o1)
                qcm._engine_decode(layer, x2, DummyTopK(ids_t, wts_t), out=o2)
                torch.musa.synchronize()
                diff12 = (o1 - o2).abs().max().item()
                assert diff12 > 1e-2, f"write-verify failed {hit_mode} T={T}: diff12={diff12}"
                ref = ref_moe_fp4(x1, ids_t, wts_t, layer)
                cos = F.cosine_similarity(o1.detach().cpu().float().flatten(), ref.flatten(), dim=0).item()
                rel = (o1.detach().cpu().float() - ref).norm().item() / max(ref.norm().item(), 1e-8)
                assert cos >= 0.9999, f"parity fail ({dtype_id},{dtype_wt}) {hit_mode} T={T}: cos={cos:.6f} rel={rel:.5f}"
        print(f"  Dtype ({str(dtype_id).split('.')[1]}, {str(dtype_wt).split('.')[1]}) 0%/50%/100% T=1,4,6: ALL PASS (cos >= 0.9999)", flush=True)

    print("\n=== 3. E2E _engine_decode LATENCY (T=1, 4, 6 at 0%/50%/100% hit, GPU hits + CPU misses) ===", flush=True)
    # Also confirm n_miss==0 skips eng.cpu_prefill by checking counters / wall-clock
    orig_cpu_prefill = eng.cpu_prefill
    cpu_calls = [0]
    def wrapped_cpu_prefill(*a, **kw):
        cpu_calls[0] += 1
        return orig_cpu_prefill(*a, **kw)
    eng.cpu_prefill = wrapped_cpu_prefill

    _OVERRIDES["HOT_EXPERTS_MAX_GPU"] = "-1"
    for T in (1, 4, 6):
        row = []
        for hit_mode, row_eids, exp_cpu in [
            ("0%_hit",   cold_set[:6],                1),
            ("50%_hit",  hot_set[:3] + cold_set[:3],  1),
            ("100%_hit", hot_set[:6],                 0),
        ]:
            ids_t = torch.tensor([row_eids for _ in range(T)], dtype=torch.int64, device=dev)
            wts_t = torch.full((T, K), 1.0 / K, dtype=torch.float32, device=dev)
            xt = torch.randn((T, H), dtype=torch.bfloat16, device=dev)
            ot = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
            cpu_calls[0] = 0
            qcm._engine_decode(layer, xt, DummyTopK(ids_t, wts_t), out=ot)
            torch.musa.synchronize()
            assert cpu_calls[0] == exp_cpu, f"{hit_mode} T={T} expected cpu_calls={exp_cpu}, got {cpu_calls[0]}"
            lat = wall_best(lambda: qcm._engine_decode(layer, xt, DummyTopK(ids_t, wts_t), out=ot))
            row.append(f"{hit_mode}={lat*1e3:.3f}ms(40L={lat*40*1e3:.1f}ms)")
        print(f"  T={T} (uncapped): " + " | ".join(row), flush=True)

    assert len(hot_set) >= 11 and len(cold_set) >= 6
    print("\n=== 4. SWEEP HOT_EXPERTS_MAX_GPU ∈ {'6:0', '6:4', '6:6', '6:8'} (PARITY + LATENCY) ===", flush=True)
    ov_ids = torch.tensor([
        hot_set[:6],
        hot_set[2:8],
        hot_set[4:10],
        hot_set[5:11],
    ], dtype=torch.int64, device=dev)
    mix_ids = torch.tensor([
        hot_set[:3] + cold_set[:3],
        hot_set[2:5] + cold_set[3:6],
        hot_set[4:7] + cold_set[1:4],
        hot_set[6:9] + cold_set[2:5],
    ], dtype=torch.int64, device=dev)
    ids6_100 = torch.tensor([hot_set[i:i+6] if i + 6 <= len(hot_set) else hot_set[:6] for i in range(6)], dtype=torch.int64, device=dev)
    ids6_50 = torch.tensor([hot_set[:3] + cold_set[:3] for _ in range(6)], dtype=torch.int64, device=dev)
    ov_wts = torch.full((4, K), 1.0 / K, dtype=torch.float32, device=dev)
    wts6 = torch.full((6, K), 1.0 / K, dtype=torch.float32, device=dev)
    x1_4 = torch.randn((4, H), generator=g, dtype=torch.bfloat16).to(dev)
    x2_4 = torch.randn((4, H), generator=g, dtype=torch.bfloat16).to(dev)
    x1_6 = torch.randn((6, H), generator=g, dtype=torch.bfloat16).to(dev)
    ref4_100 = ref_moe_fp4(x1_4, ov_ids, ov_wts, layer)
    ref4_50 = ref_moe_fp4(x1_4, mix_ids, ov_wts, layer)
    ref6_50 = ref_moe_fp4(x1_6, ids6_50, wts6, layer)

    for cap in ("6:0", "6:4", "6:6", "6:8"):
        _OVERRIDES["HOT_EXPERTS_MAX_GPU"] = cap
        o1_4 = torch.empty((4, H), dtype=torch.bfloat16, device=dev)
        o2_4 = torch.empty((4, H), dtype=torch.bfloat16, device=dev)
        o1_6 = torch.empty((6, H), dtype=torch.bfloat16, device=dev)

        # Verify parity & write-verify at T=4 100%, T=4 50%, T=6 50%
        qcm._engine_decode(layer, x1_4, DummyTopK(ov_ids, ov_wts), out=o1_4)
        qcm._engine_decode(layer, x2_4, DummyTopK(ov_ids, ov_wts), out=o2_4)
        torch.musa.synchronize()
        assert (o1_4 - o2_4).abs().max().item() > 1e-2
        assert F.cosine_similarity(o1_4.detach().cpu().float().flatten(), ref4_100.flatten(), dim=0).item() >= 0.9999
        l4_100 = wall_best(lambda: qcm._engine_decode(layer, x1_4, DummyTopK(ov_ids, ov_wts), out=o1_4))

        qcm._engine_decode(layer, x1_4, DummyTopK(mix_ids, ov_wts), out=o1_4)
        torch.musa.synchronize()
        assert F.cosine_similarity(o1_4.detach().cpu().float().flatten(), ref4_50.flatten(), dim=0).item() >= 0.9999
        l4_50 = wall_best(lambda: qcm._engine_decode(layer, x1_4, DummyTopK(mix_ids, ov_wts), out=o1_4))

        qcm._engine_decode(layer, x1_6, DummyTopK(ids6_50, wts6), out=o1_6)
        torch.musa.synchronize()
        assert F.cosine_similarity(o1_6.detach().cpu().float().flatten(), ref6_50.flatten(), dim=0).item() >= 0.9999
        l6_50 = wall_best(lambda: qcm._engine_decode(layer, x1_6, DummyTopK(ids6_50, wts6), out=o1_6))
        l6_100 = wall_best(lambda: qcm._engine_decode(layer, x1_6, DummyTopK(ids6_100, wts6), out=o1_6))

        print(
            f"  MAX_GPU={cap:<4}: T4(100%)={l4_100*1e3:.3f}ms T4(50%)={l4_50*1e3:.3f}ms | "
            f"T6(100%)={l6_100*1e3:.3f}ms T6(50%)={l6_50*1e3:.3f}ms (cos>=0.9999 PASS)",
            flush=True,
        )

    print("\n=== 5. RAW TRITON ALL-RESIDENT KERNEL LATENCY (DSPARK T=1 K=3 & T=1 K=6) ===", flush=True)
    for T, Kt in [(1, 3), (1, 6), (4, 6)]:
        ids_t = torch.tensor([hot_set[:Kt] for _ in range(T)], dtype=torch.int64, device=dev)
        wts_t = torch.full((T, Kt), 1.0 / Kt, dtype=torch.float32, device=dev)
        xt = torch.randn((T, H), dtype=torch.bfloat16, device=dev)
        out_t = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
        lt = wall_best(lambda: hep.forward_gpu_all_resident_fp8(pool, xt, ids_t, wts_t, 10.0, out_buf=out_t))
        print(f"  Raw Triton all-resident (T={T}, K={Kt}, P={T*Kt}): {lt*1e3:.3f}ms/layer", flush=True)

    print("ALL PASS", flush=True)


if __name__ == "__main__":
    main()
