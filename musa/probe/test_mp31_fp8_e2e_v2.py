#!/usr/bin/env python3
"""Step 2 verification on GPU2:
1. All 8 layers.6 projections + merged sh_w13 [4608, 5120] parity (M=1,4,6,8,300,2048)
   before and after in-place prepare_fp8_weight, including _scaled_mm wq_b.
2. MUSA Graph capture + two-input replay write-verify before & after inplace prep.
3. Original Triton w8a8_block_fp8_linear baseline on wo_a [8192x4096] M=2048.
4. Fixed Section 3 E2E wall-clock sweep (monkeypatching mpo._get_env cleanly) across
   M=1, 4, 6, 128, 512, 2048, 8192 for both 8-proj and 7-proj (merged sh_w13) layouts.
"""
import json
import sys
import time
import torch
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, "/h/sglang-qsa/python")
from sglang.srt.layers.quantization import fp8_utils as _fp8_utils
_orig_triton_w8a8_fn = _fp8_utils.triton_w8a8_block_fp8_linear

import sglang.srt.layers.moe.musa_prefill_opt as mpo
from sglang.srt.layers.moe.fp8_prefill_gemm import (
    _scale_to_f32,
    load_lib,
    mp31_fp8_blk32_smallm,
    mp31_fp8_linear,
    prepare_fp8_weight,
    select_mode,
)

_ENV_OVERRIDES: dict[str, str] = {}


def _patched_get_env(name: str, default: str = "1") -> str:
    return _ENV_OVERRIDES.get(name, default)


mpo._get_env = _patched_get_env


class DummyLayer:
    def __init__(self, w, ws):
        self.weight = w
        self.weight_scale_inv = ws


def wall_best(fn, iters=10, budget_s=12.0):
    for _ in range(3):
        fn()
    torch.musa.synchronize()
    best = 1e9
    t0s = time.perf_counter()
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.musa.synchronize()
        best = min(best, time.perf_counter() - t0)
        if time.perf_counter() - t0s > budget_s:
            break
    return best


def dequant_blk32(w, s):
    n, k = w.shape
    return (w.float().view(n // 32, 32, k // 32, 32) * s[:, None, :, None]).view(n, k).to(torch.bfloat16)


def main():
    assert load_lib() is not None
    torch.musa.set_device(0)
    dev = torch.device("musa", 0)
    base = "/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017"
    wm = json.load(open(f"{base}/model.safetensors.index.json"))["weight_map"]

    raw_projs = [
        ("wq_a", "layers.6.attn.wq_a"),
        ("wq_b", "layers.6.attn.wq_b"),
        ("wo_a", "layers.6.attn.wo_a"),
        ("wo_b", "layers.6.attn.wo_b"),
        ("wkv", "layers.6.attn.wkv"),
        ("sh_w1", "layers.6.ffn.shared_experts.w1"),
        ("sh_w2", "layers.6.ffn.shared_experts.w2"),
        ("sh_w3", "layers.6.ffn.shared_experts.w3"),
    ]

    items = []
    for tag, pfx in raw_projs:
        wf = safe_open(f"{base}/{wm[pfx + '.weight']}", framework="pt", device="cpu")
        sf = safe_open(f"{base}/{wm[pfx + '.scale']}", framework="pt", device="cpu")
        w8 = wf.get_tensor(pfx + ".weight").to(dev).contiguous()
        ws = _scale_to_f32(sf.get_tensor(pfx + ".scale").to(dev)).contiguous()
        wb = dequant_blk32(w8, ws)
        items.append((tag, w8, ws, wb))

    w1_8, ws1, wb1 = items[5][1], items[5][2], items[5][3]
    w3_8, ws3, wb3 = items[7][1], items[7][2], items[7][3]
    sh13_w8 = torch.cat([w1_8, w3_8], dim=0).contiguous()
    sh13_ws = torch.cat([ws1, ws3], dim=0).contiguous()
    sh13_wb = torch.cat([wb1, wb3], dim=0).contiguous()
    items.append(("sh_w13", sh13_w8, sh13_ws, sh13_wb))

    print("=== 1. PARITY & WRITE-VERIFY BEFORE & AFTER INPLACE PREP ===", flush=True)
    g = torch.Generator(device="cpu").manual_seed(17)
    for tag, w8_orig, ws_orig, wb in items:
        n, k = w8_orig.shape
        w8 = w8_orig.clone()
        ws = ws_orig.clone()
        mode_id, bm, bn, gn, gk = select_mode(n, k)

        for M in (1, 4, 6, 8):
            x1 = torch.randn(M, k, generator=g, dtype=torch.bfloat16).to(dev)
            x2 = torch.randn(M, k, generator=g, dtype=torch.bfloat16).to(dev)
            y1 = mp31_fp8_blk32_smallm(x1, w8, ws)
            y2 = mp31_fp8_blk32_smallm(x2, w8, ws)
            torch.musa.synchronize()
            assert (y1 - y2).abs().max().item() > 1e-2
            ref = F.linear(x1, wb).float()
            cos = F.cosine_similarity(y1.float().flatten(), ref.flatten(), dim=0).item()
            assert cos >= 0.9999, f"{tag} M={M} pre-prep smallm cos={cos}"

        w_prep, sb, meta = prepare_fp8_weight(w8, ws, bm, bn, gn, gk, mode_id, inplace=True)
        assert w_prep.data_ptr() == w8.data_ptr()

        for M in (1, 4, 6, 8):
            x1 = torch.randn(M, k, generator=g, dtype=torch.bfloat16).to(dev)
            y1 = mp31_fp8_blk32_smallm(x1, w8, ws)
            torch.musa.synchronize()
            ref = F.linear(x1, wb).float()
            cos = F.cosine_similarity(y1.float().flatten(), ref.flatten(), dim=0).item()
            assert cos >= 0.9990, f"{tag} M={M} post-prep smallm cos={cos}"

        for M in (300, 2048):
            x1 = torch.randn(M, k, generator=g, dtype=torch.bfloat16).to(dev)
            x2 = torch.randn(M, k, generator=g, dtype=torch.bfloat16).to(dev)
            o1 = mp31_fp8_linear(x1, w8, sb, mode_id, bm, gk, meta=meta)
            o2 = mp31_fp8_linear(x2, w8, sb, mode_id, bm, gk, meta=meta)
            torch.musa.synchronize()
            assert (o1 - o2).abs().max().item() > 1e-2
            ref = F.linear(x1, wb).float()
            cos = F.cosine_similarity(o1.float().flatten(), ref.flatten(), dim=0).item()
            rel = (o1.float() - ref).norm().item() / ref.norm().item()
            assert cos >= 0.9990, f"{tag} M={M} prefill cos={cos}"
            if M == 2048:
                sm_tag = "scaled_mm" if meta.get("sb_row") is not None else f"mode={mode_id}(gk={gk})"
                print(f"  {tag:<7} [{n:>5}x{k:<4}] {sm_tag:<14} cos={cos:.6f} rel={rel:.5f}", flush=True)

    print("\n=== 2. MUSA GRAPH CAPTURE & TWO-INPUT REPLAY (PRE & POST INPLACE PREP) ===", flush=True)
    for tag, w8_orig, ws_orig, _ in items[:4]:
        n, k = w8_orig.shape
        w_fresh = w8_orig.clone()
        ws_fresh = ws_orig.clone()
        for M in (1, 4, 6):
            x_in = torch.empty((M, k), dtype=torch.bfloat16, device=dev)
            out_g = torch.empty((M, n), dtype=torch.bfloat16, device=dev)
            mp31_fp8_blk32_smallm(x_in, w_fresh, ws_fresh, out=out_g)
            torch.musa.synchronize()
            gr = torch.musa.MUSAGraph() if hasattr(torch.musa, "MUSAGraph") else torch.musa.graph
            with torch.musa.graph(gr):
                mp31_fp8_blk32_smallm(x_in, w_fresh, ws_fresh, out=out_g)
            x1 = torch.randn(M, k, generator=g, dtype=torch.bfloat16).to(dev)
            x2 = torch.randn(M, k, generator=g, dtype=torch.bfloat16).to(dev)
            x_in.copy_(x1); gr.replay(); torch.musa.synchronize(); r1 = out_g.clone()
            x_in.copy_(x2); gr.replay(); torch.musa.synchronize(); r2 = out_g.clone()
            assert (r1 - r2).abs().max().item() > 1e-2

            if M == 1:
                mid, bm, bn, gn, gk = select_mode(n, k)
                prepare_fp8_weight(w_fresh, ws_fresh, bm, bn, gn, gk, mid, inplace=True)
            x_in.copy_(x1); gr.replay(); torch.musa.synchronize(); p1 = out_g.clone()
            x_in.copy_(x2); gr.replay(); torch.musa.synchronize(); p2 = out_g.clone()
            diff_post = (p1 - p2).abs().max().item()
            ref_cur = dequant_blk32(w_fresh, ws_fresh)
            cos_post = F.cosine_similarity(p1.float().flatten(), F.linear(x1, ref_cur).float().flatten(), dim=0).item()
            assert diff_post > 1e-2 and cos_post >= 0.9999
        print(f"  Graph {tag:<6} M=1,4,6 capture/replay pre+post inplace prep: PASS (cos={cos_post:.6f}, diff={diff_post:.2f})", flush=True)

    print("\n=== 3. ORIGINAL TRITON w8a8_block_fp8_linear BASELINE (wo_a [8192x4096], M=2048) ===", flush=True)
    _, wo_w8, wo_ws, _ = items[2]
    x_tri = torch.randn(2048, 4096, dtype=torch.bfloat16, device=dev)
    try:
        t_orig_tri = wall_best(
            lambda: _orig_triton_w8a8_fn(x_tri, wo_w8, [32, 32], wo_ws, act_scale_ue8m0=True),
            iters=3,
        )
        tflops_tri = 2 * 2048 * 8192 * 4096 / t_orig_tri / 1e12
        print(f"  orig triton_w8a8_block_fp8_linear wo_a M=2048: {t_orig_tri*1e3:.3f}ms ({tflops_tri:.2f} TFLOPS)", flush=True)
    except Exception as exc:
        print(f"  orig triton_w8a8_block_fp8_linear failed: {exc}", flush=True)

    print("\n=== 4. FIXED END-TO-END WALL-CLOCK SWEEP (REAL monkeypatched _get_env) ===", flush=True)
    layout8 = items[:8]
    # 7-proj SGLang layout: wq_a, wq_b, wo_a, wo_b, wkv, sh_w13, sh_w2
    layout7 = [items[0], items[1], items[2], items[3], items[4], items[8], items[6]]

    # Pre-construct persistent layers per mode so one-time prep / caching executes accurately
    cache_layers = {t: DummyLayer(w, ws) for t, w, ws, _ in items}
    for t, _, _, wb in items:
        cache_layers[t]._xts_w_bf16_cache = wb
    otf_layers = {t: DummyLayer(w.clone(), ws.clone()) for t, w, ws, _ in items}
    all_layers = {t: DummyLayer(w.clone(), ws.clone()) for t, w, ws, _ in items}
    hyb_layers = {t: DummyLayer(w.clone(), ws.clone()) for t, w, ws, _ in items}

    # Measure every shape for every mode at all M
    per_shape = {}  # (mode_name, M, tag) -> seconds
    modes_cfg = [
        ("bf16_cache", {"FAST_BLK32": "1", "FAST_BLK32_CACHE_BF16": "1"}, cache_layers),
        ("bf16_otf", {"FAST_BLK32": "1", "FAST_BLK32_CACHE_BF16": "0", "FAST_BLK32_PREFILL_FP8": "0", "FAST_FP8_GEMV": "0"}, otf_layers),
        ("fp8_all", {"FAST_BLK32": "1", "FAST_BLK32_CACHE_BF16": "0", "FAST_BLK32_PREFILL_FP8": "1", "FAST_BLK32_FP8_MIN_M": "128", "FAST_BLK32_FP8_MIN_N": "512", "FAST_FP8_GEMV": "1", "FAST_FP8_GEMV_NATIVE": "1"}, all_layers),
        ("fp8_hyb", {"FAST_BLK32": "1", "FAST_BLK32_CACHE_BF16": "0", "FAST_BLK32_PREFILL_FP8": "1", "FAST_BLK32_FP8_MIN_M": "128", "FAST_BLK32_FP8_MIN_N": "2048", "FAST_FP8_GEMV": "1", "FAST_FP8_GEMV_NATIVE": "1"}, hyb_layers),
    ]

    for M in (1, 4, 6, 128, 512, 2048, 8192):
        for tag, w8_o, ws_o, wb in items:
            n, k = w8_o.shape
            x = torch.randn(M, k, dtype=torch.bfloat16, device=dev)
            for mname, cfg, lmap in modes_cfg:
                _ENV_OVERRIDES.clear()
                _ENV_OVERRIDES.update(cfg)
                lyr = lmap[tag]
                per_shape[(mname, M, tag)] = wall_best(
                    lambda: mpo._fast_blk32_dequant_linear(x, lyr.weight, lyr.weight_scale_inv, None, "1", layer=lyr),
                    iters=10,
                )

    # Assert exact intended execution paths!
    for tag, w8_o, _, _ in items:
        n, _ = w8_o.shape
        assert getattr(all_layers[tag], "_xts_mp31_fp8", None) is not None, f"fp8_all did not prep {tag}"
        assert getattr(all_layers[tag], "_xts_w_bf16_cache", None) is None
        assert getattr(otf_layers[tag], "_xts_mp31_fp8", None) is None
        assert getattr(otf_layers[tag], "_xts_w_bf16_cache", None) is None
        assert getattr(hyb_layers[tag], "_xts_w_bf16_cache", None) is None
        if n >= 2048:
            assert getattr(hyb_layers[tag], "_xts_mp31_fp8", None) is not None, f"fp8_hyb missed {tag}"
        else:
            assert getattr(hyb_layers[tag], "_xts_mp31_fp8", None) is None, f"fp8_hyb prepped narrow {tag}"
    print("  [Path assertions PASS: zero cache in otf/fp8_all/fp8_hyb; MIN_N=2048 exact]", flush=True)

    for lname, lay in [("8-PROJ LAYOUT", layout8), ("7-PROJ SGLANG LAYOUT (merged sh_w13)", layout7)]:
        print(f"\n--- {lname} ---", flush=True)
        for M in (1, 4, 6, 128, 512, 2048, 8192):
            s = {mname: sum(per_shape[(mname, M, t)] for t, *_ in lay) for mname, _, _ in modes_cfg}
            print(
                f"  M={M:<4}: bf16_cache={s['bf16_cache']*1e3:5.2f}ms(40L={s['bf16_cache']*40*1e3:6.1f}ms) | "
                f"bf16_otf={s['bf16_otf']*1e3:5.2f}ms(40L={s['bf16_otf']*40*1e3:6.1f}ms) | "
                f"fp8_all={s['fp8_all']*1e3:5.2f}ms(40L={s['fp8_all']*40*1e3:6.1f}ms) | "
                f"fp8_hyb={s['fp8_hyb']*1e3:5.2f}ms(40L={s['fp8_hyb']*40*1e3:6.1f}ms)",
                flush=True,
            )

    for M in (2048, 8192):
        print(f"\n--- Per-Projection Breakdown M={M} (us) ---", flush=True)
        for tag, w8_o, _, _ in items:
            n, k = w8_o.shape
            c = per_shape[("bf16_cache", M, tag)] * 1e6
            o = per_shape[("bf16_otf", M, tag)] * 1e6
            a = per_shape[("fp8_all", M, tag)] * 1e6
            h = per_shape[("fp8_hyb", M, tag)] * 1e6
            print(
                f"  {tag:<7} [{n:>5}x{k:<4}] cache={c:6.1f}us | otf={o:6.1f}us | fp8_all={a:6.1f}us ({2*M*n*k/(a*1e-6)/1e12:5.1f}T) | hyb={h:6.1f}us",
                flush=True,
            )
    print("ALL PASS", flush=True)


if __name__ == "__main__":
    main()
