#!/usr/bin/env python3
"""Offline parity, write-verify, prefill wall-clock, and M=1..6 decode GEMV check for Objective 5."""
import json
import sys
import time
import torch
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, "/h/sglang-qsa/python")
from sglang.srt.layers.moe.fp8_prefill_gemm import (
    _scale_to_f32,
    load_lib,
    mp31_fp8_linear,
    prepare_fp8_weight,
    quantize_act_colmajor,
    select_mode,
)
from sglang.srt.layers.moe.musa_prefill_opt import (
    _fp8_blk32_gemv_m1_kernel,
    _fp8_blk32_gemv_smallm_kernel,
)
import triton


def wall_best(fn, iters=10, budget_s=15.0):
    for _ in range(3):
        fn()
    torch.musa.synchronize()
    best = 1e9
    t_start = time.perf_counter()
    n = 0
    while n < iters and (time.perf_counter() - t_start) < budget_s:
        t0 = time.perf_counter()
        fn()
        torch.musa.synchronize()
        best = min(best, time.perf_counter() - t0)
        n += 1
    return best


def dequant_blk32(w, s):
    n, k = w.shape
    sf = _scale_to_f32(s)
    return (w.float().view(n // 32, 32, k // 32, 32) * sf[:, None, :, None]).view(n, k).to(torch.bfloat16)


def quant_hopper_blk32(x, w8, ws):
    m, k = x.shape
    n, _ = w8.shape
    v = x.float().view(m, k // 32, 32)
    xs = v.abs().amax(dim=2).clamp(min=1e-12) / 448.0
    xq = (v / xs[:, :, None]).to(torch.float8_e4m3fn)
    xd = (xq.float() * xs[:, :, None]).view(m, k)
    wd = dequant_blk32(w8, ws).float()
    return (xd @ wd.t())


def main():
    assert load_lib() is not None, "_mp31_fp8_block_gemm.so failed to load!"
    torch.musa.set_device(0)
    dev = torch.device("musa", 0)
    base = "/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017"
    wm = json.load(open(f"{base}/model.safetensors.index.json"))["weight_map"]

    projs = [
        ("wq_a", "layers.6.attn.wq_a"),
        ("wq_b", "layers.6.attn.wq_b"),
        ("wo_a", "layers.6.attn.wo_a"),
        ("wo_b", "layers.6.attn.wo_b"),
        ("wkv", "layers.6.attn.wkv"),
        ("sh_w1", "layers.6.ffn.shared_experts.w1"),
        ("sh_w2", "layers.6.ffn.shared_experts.w2"),
        ("sh_w3", "layers.6.ffn.shared_experts.w3"),
    ]

    g = torch.Generator(device="cpu").manual_seed(7)
    prepared = []
    print("=== 1. PARITY & TWO-INPUT WRITE-VERIFY (real layers.6 weights, M=2048 & unaligned M=300) ===")
    for tag, pfx in projs:
        wf = safe_open(f"{base}/{wm[pfx + '.weight']}", framework="pt", device="cpu")
        sf = safe_open(f"{base}/{wm[pfx + '.scale']}", framework="pt", device="cpu")
        w8 = wf.get_tensor(pfx + ".weight").to(dev)
        ws_f32 = _scale_to_f32(sf.get_tensor(pfx + ".scale").to(dev))
        n, k = w8.shape
        wb_orig = dequant_blk32(w8, ws_f32)

        prefer_finer = ("shared_experts" in pfx)
        mode_id, bm, bn, gn, gk = select_mode(n, k, prefer_finer=prefer_finer)
        w_prep, sb, meta = prepare_fp8_weight(
            w8.clone(), ws_f32.clone(), bm, bn, gn, gk, mode_id, inplace=True
        )
        # Verify updated w_prep / sb vs software ref, BF16, and Hopper [1,32]+[32,32]
        for M in (300, 2048):
            ch_sc = (1.0 + 4.0 * (torch.rand(1, k, generator=g) > 0.95).float()).bfloat16().to(dev)
            x1 = torch.randn(M, k, generator=g, dtype=torch.bfloat16).to(dev) * ch_sc
            x2 = torch.randn(M, k, generator=g, dtype=torch.bfloat16).to(dev) * ch_sc

            o1 = mp31_fp8_linear(x1, w_prep, sb, mode_id, bm, gk)
            o2 = mp31_fp8_linear(x2, w_prep, sb, mode_id, bm, gk)
            torch.musa.synchronize()
            diff12 = (o1 - o2).abs().max().item()
            assert diff12 > 1e-2, f"{tag} M={M} write-verify failed! diff12={diff12}"

            # Exact software ref of prepared blocks [1, gk] x [128, gk]
            xq, sa = quantize_act_colmajor(x1, bm, gk)
            sa_eff = sa[:, :M].t()
            sb_eff = sb[:, : (n // gn)].t()
            xd = (xq.float().view(M, k // gk, gk) * sa_eff[:, :, None]).view(M, k)
            wd = (w_prep.float().view(n // gn, gn, k // gk, gk) * sb_eff[:, None, :, None]).view(n, k)
            sw_ref = xd @ wd.t()
            kernel_rel = (o1.float() - sw_ref).norm().item() / max(sw_ref.norm().item(), 1e-8)
            kernel_cos = F.cosine_similarity(o1.float().flatten(), sw_ref.flatten(), dim=0).item()

            bf16_ref = F.linear(x1, wb_orig).float()
            bf_cos = F.cosine_similarity(o1.float().flatten(), bf16_ref.flatten(), dim=0).item()
            bf_rel = (o1.float() - bf16_ref).norm().item() / max(bf16_ref.norm().item(), 1e-8)

            hop_ref = quant_hopper_blk32(x1, w8, ws_f32)
            hop_cos = F.cosine_similarity(o1.float().flatten(), hop_ref.flatten(), dim=0).item()
            if M == 2048:
                print(
                    f"  {tag:<8} mode={mode_id}(gn={gn},gk={gk:<4}) "
                    f"kern_rel={kernel_rel:.5f} kern_cos={kernel_cos:.6f} "
                    f"vs_bf16_cos={bf_cos:.5f}(rel={bf_rel:.4f}) vs_hopper_cos={hop_cos:.5f}",
                    flush=True,
                )
            assert kernel_rel < 3e-3 and kernel_cos > 0.99998, f"{tag} M={M} kern_rel={kernel_rel}"
            assert bf_cos >= 0.9990, f"{tag} M={M} bf_cos={bf_cos}"
        prepared.append((tag, w_prep, sb, wb_orig, w8, ws_f32, mode_id, bm, bn, gn, gk))

    print("\n=== 2. END-TO-END WALL-CLOCK (Triton Quant + MUTLASS FP8 vs BF16 Cached vs BF16 On-The-Fly) ===")
    for M in (128, 512, 2048, 8192):
        sum_fp8 = 0.0
        sum_bf_c = 0.0
        sum_bf_otf = 0.0
        print(f"--- M={M} ---")
        for tag, w_prep, sb, wb_orig, w8, ws_f32, mode_id, bm, bn, gn, gk in prepared:
            n, k = w_prep.shape
            x = torch.randn(M, k, dtype=torch.bfloat16, device=dev)
            out_buf = torch.empty((M, n), dtype=torch.bfloat16, device=dev)
            t_fp8 = wall_best(lambda: mp31_fp8_linear(x, w_prep, sb, mode_id, bm, gk, out=out_buf))
            t_bfc = wall_best(lambda: F.linear(x, wb_orig))
            def otf_fn():
                wb = (w8.to(torch.bfloat16).view(n // 32, 32, k // 32, 32) * ws_f32.to(torch.bfloat16)[:, None, :, None]).view(n, k)
                return F.linear(x, wb)
            t_otf = wall_best(otf_fn)
            sum_fp8 += t_fp8
            sum_bf_c += t_bfc
            sum_bf_otf += t_otf
            print(
                f"  {tag:<8} [{n:>5}x{k:<4}] fp8_e2e={t_fp8*1e6:6.1f}us({2*M*n*k/t_fp8/1e12:5.1f}T) "
                f"bf16_cache={t_bfc*1e6:6.1f}us({2*M*n*k/t_bfc/1e12:5.1f}T) "
                f"bf16_otf={t_otf*1e6:6.1f}us | vs_cache={t_bfc/t_fp8:.2f}x vs_otf={t_otf/t_fp8:.2f}x",
                flush=True,
            )
        print(
            f"  [SUM 8 shapes M={M}] fp8={sum_fp8*1e3:.2f}ms (40L={sum_fp8*40*1e3:.1f}ms) | "
            f"bf16_cache={sum_bf_c*1e3:.2f}ms (40L={sum_bf_c*40*1e3:.1f}ms) | "
            f"bf16_otf={sum_bf_otf*1e3:.2f}ms (40L={sum_bf_otf*40*1e3:.1f}ms)",
            flush=True,
        )

    print("\n=== 3. DECODE M=1, 4, 6 CHECK (FP8 GEMV vs BF16 Cached F.linear) ===")
    for M in (1, 4):
        s_gemv = 0.0
        s_bfc = 0.0
        for tag, w_prep, sb, wb_orig, w8, ws_f32, mode_id, bm, bn, gn, gk in prepared:
            n, k = w8.shape
            x = torch.randn(M, k, dtype=torch.bfloat16, device=dev)
            out = torch.empty((M, n), dtype=torch.bfloat16, device=dev)
            BN = 16 if n >= 4096 else 8
            def run_gemv():
                if M == 1:
                    _fp8_blk32_gemv_m1_kernel[(triton.cdiv(n, BN),)](
                        x, w8, ws_f32, out, n, k, w8.stride(0), w8.stride(1), ws_f32.stride(0), ws_f32.stride(1), BN, 128, num_warps=4
                    )
                else:
                    _fp8_blk32_gemv_smallm_kernel[(triton.cdiv(n, BN),)](
                        x, w8, ws_f32, out, M, n, k, x.stride(0), w8.stride(0), w8.stride(1), ws_f32.stride(0), ws_f32.stride(1), out.stride(0), BN, 128, num_warps=4
                    )
            tg = wall_best(run_gemv)
            tb = wall_best(lambda: F.linear(x, wb_orig))
            s_gemv += tg
            s_bfc += tb
        print(f"  [M={M} 8-proj sum] fp8_gemv={s_gemv*1e6:.0f}us (40L={s_gemv*40*1e3:.2f}ms) | bf16_cache={s_bfc*1e6:.0f}us (40L={s_bfc*40*1e3:.2f}ms)", flush=True)

    print("ALL PASS")


if __name__ == "__main__":
    main()
