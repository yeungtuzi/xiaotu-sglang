#!/usr/bin/env python3
"""GPU0 (CUDA SM80) unit tests & L2-cold micro-benchmarks for Qwen4 SM80 optimizations.

MUST run with CUDA_VISIBLE_DEVICES=0 to stay strictly isolated from GPU1/GPU2 (:8700).
"""
from __future__ import annotations

import math
import statistics
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.ops.gemm.hc_mix import fused_hc_mix
from sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm import grouped_gemma_rmsnorm
from sglang.srt.layers.attention.qsa.sparse_attn import (
    qwen_sparse_fa2_cu_seqlens_triton,
    qwen_sparse_kv_extraction_compact_triton,
)
from sglang.srt.layers.sm80_qwen4_opt import (
    Sm80Fp8MarlinHybridLinearMethod,
    forward_sm80_mtp_marlin_moe,
    install_sm80_w4_draft_lm_head,
    load_sm80_qwen4_ext,
    quantize_gated_residual_fp8_sm80,
    quantize_linear_to_sm80_fp8_marlin,
    quantize_mtp_experts_sm80_w4_marlin,
    sm80_hc_mix_forward,
    sm80_qsa_paged_sparse_decode,
)

DEVICE = torch.device("cuda:0")
_L2_FLUSH = torch.empty((16 * 1024 * 1024,), dtype=torch.int32, device=DEVICE)  # 64 MB


def flush_l2() -> None:
    _L2_FLUSH.zero_()


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item())


def bench_cold_us(fn, warmup: int = 8, iters: int = 30) -> float:
    for _ in range(warmup):
        flush_l2()
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        flush_l2()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize()
        times.append(ev0.elapsed_time(ev1) * 1000.0)
    return statistics.median(times)


class DummyLinear(nn.Module):
    def __init__(self, n: int, k: int, dtype=torch.bfloat16):
        super().__init__()
        self.weight = nn.Parameter(
            (torch.randn((n, k), device=DEVICE, dtype=torch.float32) * (1.0 / math.sqrt(k))).to(dtype),
            requires_grad=False,
        )
        self.quant_method = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.quant_method is not None:
            return self.quant_method.apply(self, x)
        return F.linear(x, self.weight)


def test_and_bench_linears() -> None:
    print("\n=== Test 1: SM80 FP8-Marlin Dense + W4A16 Marlin LM Head ===")
    shapes = [
        ("in_proj_qkvz", 12288, 2048),
        ("out_proj", 2048, 4096),
        ("qkv_proj", 9216, 2048),
        ("sh_gate_up", 1024, 2048),
        ("sh_down", 2048, 512),
        ("lm_head", 248320, 2048),
    ]
    for name, n, k in shapes:
        mod_bf16 = DummyLinear(n, k)
        w_ref = mod_bf16.weight.detach().clone()

        for gs in (128, -1):
            mod_fp8 = DummyLinear(n, k)
            mod_fp8.weight.data.copy_(w_ref)
            ok = quantize_linear_to_sm80_fp8_marlin(mod_fp8, group_size=gs)
            assert ok, f"FP8 marlin quant failed for {name} gs={gs}"

            x1 = torch.randn((1, k), device=DEVICE, dtype=torch.bfloat16)
            ref1 = F.linear(x1, w_ref)
            out1 = mod_fp8(x1)
            c1 = cos_sim(out1, ref1)
            assert c1 >= 0.998, f"{name} FP8 gs={gs} low cos={c1}"

            ms_set = [1, 4, 16] if name == "lm_head" else [1, 4, 16, 512, 2048]
            res = []
            for m in ms_set:
                xm = torch.randn((m, k), device=DEVICE, dtype=torch.bfloat16)
                t_bf16 = bench_cold_us(lambda: F.linear(xm, w_ref))
                t_fp8 = bench_cold_us(lambda: mod_fp8(xm))
                res.append(f"M={m}: {t_bf16:.1f}->{t_fp8:.1f}us ({t_bf16/t_fp8:.2f}x)")
            print(f"  [{name} ({n}x{k}) FP8 gs={gs:3d}] cos={c1:.5f} | " + " ; ".join(res))
            del mod_fp8

        if name == "lm_head":
            for w4_mode in ("nvfp4", "uint4b8"):
                mod_w4 = DummyLinear(n, k)
                ok = install_sm80_w4_draft_lm_head(mod_w4, w_ref, mode=w4_mode, group_size=128)
                assert ok
                x1 = torch.randn((1, k), device=DEVICE, dtype=torch.bfloat16)
                ref1 = F.linear(x1, w_ref)
                out1 = mod_w4(x1)
                c1 = cos_sim(out1, ref1)
                assert c1 >= 0.990, f"lm_head {w4_mode} low cos={c1}"
                t1 = bench_cold_us(lambda: mod_w4(x1))
                x4 = torch.randn((4, k), device=DEVICE, dtype=torch.bfloat16)
                t4 = bench_cold_us(lambda: mod_w4(x4))
                w_bytes = mod_w4.weight.numel() * mod_w4.weight.element_size() + mod_w4.weight_scale.numel() * mod_w4.weight_scale.element_size()
                print(f"  [lm_head {w4_mode}] cos={c1:.5f} mem={w_bytes/1e6:.1f}MB M=1:{t1:.1f}us M=4:{t4:.1f}us")
                del mod_w4

        del mod_bf16, w_ref
        torch.cuda.empty_cache()


def test_and_bench_mtp_moe() -> None:
    print("\n=== Test 2: SM80 4-bit Marlin MTP MoE (E=256, I=512, H=2048, topk=8) ===")
    E, I, H, topk = 256, 512, 2048, 8
    w13 = (torch.randn((E, 2 * I, H), device=DEVICE, dtype=torch.float32) * 0.02).to(torch.bfloat16)
    w2 = (torch.randn((E, H, I), device=DEVICE, dtype=torch.float32) * 0.02).to(torch.bfloat16)

    class DummyTopK:
        def __init__(self, router_logits, topk_weights, topk_ids):
            self.router_logits = router_logits
            self.topk_weights = topk_weights
            self.topk_ids = topk_ids

    for mode in ("nvfp4", "uint4b8"):
        layer = nn.Module()
        layer.num_experts = E
        layer.routed_scaling_factor = None
        layer.activation = "silu"
        layer.w13_weight = nn.Parameter(w13.clone(), requires_grad=False)
        layer.w2_weight = nn.Parameter(w2.clone(), requires_grad=False)
        assert quantize_mtp_experts_sm80_w4_marlin(layer, mode=mode, group_size=128)

        for M in (1, 2, 4):
            x = torch.randn((M, H), device=DEVICE, dtype=torch.bfloat16)
            ids = torch.stack([torch.randperm(E, device=DEVICE, dtype=torch.int32)[:topk] for _ in range(M)])
            wts = torch.softmax(torch.randn((M, topk), device=DEVICE, dtype=torch.float32), dim=-1)
            rlogits = torch.zeros((M, E), device=DEVICE, dtype=torch.bfloat16)
            tk = DummyTopK(rlogits, wts, ids)

            # Exact reference
            ref = torch.zeros_like(x, dtype=torch.float32)
            for m_i in range(M):
                for j in range(topk):
                    eid = int(ids[m_i, j].item())
                    wt = float(wts[m_i, j].item())
                    gu = F.linear(x[m_i : m_i + 1], w13[eid])
                    g, u = gu.chunk(2, dim=-1)
                    act = F.silu(g) * u
                    ref[m_i] += wt * F.linear(act, w2[eid]).squeeze(0).float()

            out = forward_sm80_mtp_marlin_moe(layer, x, tk)
            c = cos_sim(out, ref.to(torch.bfloat16))
            assert c >= 0.980, f"MTP MoE {mode} M={M} low cos={c}"

            # Also verify CUDA Graph capture + replay!
            g_x = x.clone()
            _ = forward_sm80_mtp_marlin_moe(layer, g_x, tk)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                g_out = forward_sm80_mtp_marlin_moe(layer, g_x, tk)
            g.replay()
            assert torch.allclose(g_out, out, atol=1e-2, rtol=1e-2)

            t_us = bench_cold_us(lambda: forward_sm80_mtp_marlin_moe(layer, x, tk))
            print(f"  [MTP MoE {mode:7s} M={M}] cos={c:.5f} graph=OK cold={t_us:.1f}us")
        del layer
        torch.cuda.empty_cache()


def test_and_bench_hc_mix() -> None:
    print("\n=== Test 3: SM80 Barrier-Free HyperConnection Mix (HC=4, HS=2048, R=256) ===")
    load_sm80_qwen4_ext()
    HC, HS, R = 4, 2048, 256
    K = HC * HS
    gamma = torch.randn((K,), device=DEVICE, dtype=torch.bfloat16) * 0.1
    w_down = (torch.randn((R, K), device=DEVICE, dtype=torch.float32) * (1.0 / math.sqrt(K))).to(torch.bfloat16)
    w_up = (torch.randn((K, R), device=DEVICE, dtype=torch.float32) * (1.0 / math.sqrt(R))).to(torch.bfloat16)

    mod = nn.Module()
    mod.input_mix_weight_down = nn.Linear(K, R, bias=False, device=DEVICE, dtype=torch.bfloat16)
    mod.input_mix_weight_up = nn.Linear(R, K, bias=False, device=DEVICE, dtype=torch.bfloat16)
    mod.input_mix_weight_down.weight.data.copy_(w_down)
    mod.input_mix_weight_up.weight.data.copy_(w_up)
    assert quantize_gated_residual_fp8_sm80(mod)

    for M in (1, 2, 4, 8):
        hyper_in = torch.randn((M, K), device=DEVICE, dtype=torch.bfloat16)
        x_norm = grouped_gemma_rmsnorm(hyper_in, gamma, HS, 1e-6)
        ref = fused_hc_mix(x_norm, w_down, w_up, HC, HS)

        mod._xts_sm80_hc_fp8 = False
        out_bf16 = sm80_hc_mix_forward(mod, x_norm, w_down, w_up, HC, HS)
        c_bf16 = cos_sim(out_bf16, ref)
        assert c_bf16 >= 0.9999, f"HC BF16 M={M} low cos={c_bf16}"

        mod._xts_sm80_hc_fp8 = True
        out_fp8 = sm80_hc_mix_forward(mod, x_norm, w_down, w_up, HC, HS)
        c_fp8 = cos_sim(out_fp8, ref)
        assert c_fp8 >= 0.999, f"HC FP8 M={M} low cos={c_fp8}"

        # CUDA Graph verify
        g_in = x_norm.clone()
        _ = sm80_hc_mix_forward(mod, g_in, w_down, w_up, HC, HS)
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            g_out = sm80_hc_mix_forward(mod, g_in, w_down, w_up, HC, HS)
        cg.replay()
        assert torch.allclose(g_out, out_fp8, atol=1e-3, rtol=1e-3)

        t_norm = bench_cold_us(lambda: grouped_gemma_rmsnorm(hyper_in, gamma, HS, 1e-6))
        t_old = bench_cold_us(lambda: fused_hc_mix(x_norm, w_down, w_up, HC, HS))
        mod._xts_sm80_hc_fp8 = False
        t_new_bf16 = bench_cold_us(lambda: sm80_hc_mix_forward(mod, x_norm, w_down, w_up, HC, HS))
        mod._xts_sm80_hc_fp8 = True
        t_new_fp8 = bench_cold_us(lambda: sm80_hc_mix_forward(mod, x_norm, w_down, w_up, HC, HS))
        print(
            f"  [HC M={M}] rmsnorm={t_norm:.1f}us | old={t_old:.1f}us -> "
            f"bf16={t_new_bf16:.1f}us ({t_old/t_new_bf16:.2f}x, cos={c_bf16:.6f}) | "
            f"fp8={t_new_fp8:.1f}us ({t_old/t_new_fp8:.2f}x, cos={c_fp8:.6f}) | "
            f"81x savings={(t_old - t_new_fp8)*81/1000:.2f}ms/step"
        )


def test_and_bench_qsa() -> None:
    print("\n=== Test 4: SM80 Direct Paged Sparse QSA Decode (H_q=16, H_kv=2, D=256, topk=2051) ===")
    from sglang.srt.layers.attention.qwen_sparse_attn_backend import _resolve_flash_attn_varlen_func

    fa_varlen = _resolve_flash_attn_varlen_func()
    H_Q, H_KV, D, TOPK = 16, 2, 256, 2051
    SLOTS = 32768
    MAX_CTX = 8192
    k_buf = torch.randn((SLOTS, H_KV, D), device=DEVICE, dtype=torch.bfloat16)
    v_buf = torch.randn((SLOTS, H_KV, D), device=DEVICE, dtype=torch.bfloat16)
    req_to_token = torch.randint(0, SLOTS, (16, MAX_CTX), device=DEVICE, dtype=torch.int32)
    scale = D ** -0.5

    for B, slen in ((1, 512), (1, 4096), (4, 4096), (8, 4096), (1, 100)):
        q = torch.randn((B, H_Q, D), device=DEVICE, dtype=torch.bfloat16)
        req_idx = torch.arange(B, device=DEVICE, dtype=torch.int32)
        seq_lens = torch.full((B,), slen, device=DEVICE, dtype=torch.int32)
        topk_idx = torch.full((B, TOPK), -1, device=DEVICE, dtype=torch.int32)
        valid_n = min(TOPK, slen)
        for bi in range(B):
            perm = torch.randperm(slen, device=DEVICE, dtype=torch.int32)[:valid_n]
            topk_idx[bi, :valid_n] = perm

        # Baseline SGLang SM80 QSA path (fa2_cu_seqlens + compact_kv + flash_attn_varlen)
        valid_counts = torch.empty(B, dtype=torch.int32, device=DEVICE)
        cu_k = torch.empty(B + 1, dtype=torch.int32, device=DEVICE)
        cu_q = torch.arange(B + 1, dtype=torch.int32, device=DEVICE)
        packed_k = torch.empty((B * TOPK, H_KV, D), dtype=torch.bfloat16, device=DEVICE)
        packed_v = torch.empty((B * TOPK, H_KV, D), dtype=torch.bfloat16, device=DEVICE)

        def run_old():
            qwen_sparse_fa2_cu_seqlens_triton(seq_lens, topk_idx, valid_counts, cu_k, B, TOPK)
            qwen_sparse_kv_extraction_compact_triton(
                k_buf, v_buf, req_to_token, req_idx, topk_idx, seq_lens, cu_k, packed_k, packed_v, B, TOPK
            )
            return fa_varlen(
                q=q, k=packed_k, v=packed_v, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
                max_seqlen_q=1, max_seqlen_k=TOPK, softmax_scale=scale, causal=True,
            ).reshape(B, -1)

        def run_new():
            return sm80_qsa_paged_sparse_decode(
                q, k_buf, v_buf, req_to_token, req_idx, topk_idx, seq_lens, scale
            )

        ref = run_old()
        out = run_new()
        c = cos_sim(out, ref)
        max_diff = float((out.float() - ref.float()).abs().max().item())
        assert c >= 0.9999 and max_diff < 2e-2, f"QSA B={B} slen={slen} cos={c} diff={max_diff}"

        # Verify CUDA Graph capture & dynamic replay
        g_q = q.clone()
        _ = sm80_qsa_paged_sparse_decode(g_q, k_buf, v_buf, req_to_token, req_idx, topk_idx, seq_lens, scale)
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            g_out = sm80_qsa_paged_sparse_decode(g_q, k_buf, v_buf, req_to_token, req_idx, topk_idx, seq_lens, scale)
        cg.replay()
        assert torch.allclose(g_out, out, atol=1e-3, rtol=1e-3)

        t_old = bench_cold_us(run_old)
        t_new_w1_32 = bench_cold_us(
            lambda: sm80_qsa_paged_sparse_decode(
                q, k_buf, v_buf, req_to_token, req_idx, topk_idx, seq_lens, scale, num_splits=32, warps_per_cta=1
            )
        )
        t_new_w1_54 = bench_cold_us(
            lambda: sm80_qsa_paged_sparse_decode(
                q, k_buf, v_buf, req_to_token, req_idx, topk_idx, seq_lens, scale, num_splits=54, warps_per_cta=1
            )
        )
        t_new_w2_32 = bench_cold_us(
            lambda: sm80_qsa_paged_sparse_decode(
                q, k_buf, v_buf, req_to_token, req_idx, topk_idx, seq_lens, scale, num_splits=32, warps_per_cta=2
            )
        )
        best_t = min(t_new_w1_32, t_new_w1_54, t_new_w2_32)
        print(
            f"  [QSA B={B} slen={slen:4d}] cos={c:.6f} max_diff={max_diff:.4f} | "
            f"old={t_old:.1f}us -> w1/s32={t_new_w1_32:.1f} w1/s54={t_new_w1_54:.1f} w2/s32={t_new_w2_32:.1f}us "
            f"(best={t_old/best_t:.2f}x) | 10x savings={(t_old - best_t)*10/1000:.2f}ms/step"
        )

        # Native FP8 KV (float8_e4m3fn & float8_e5m2) QSA correctness, CUDA graph, & bandwidth test
        if (B, slen) in ((1, 4096), (4, 4096), (8, 4096)):
            for fp8_dtype, tag in ((torch.float8_e4m3fn, "fp8_e4m3"), (torch.float8_e5m2, "fp8_e5m2")):
                k_fp8 = k_buf.to(fp8_dtype)
                v_fp8 = v_buf.to(fp8_dtype)
                k_deq = k_fp8.to(torch.bfloat16)
                v_deq = v_fp8.to(torch.bfloat16)
                ref_fp8 = sm80_qsa_paged_sparse_decode(
                    q, k_deq, v_deq, req_to_token, req_idx, topk_idx, seq_lens, scale
                )
                out_fp8 = sm80_qsa_paged_sparse_decode(
                    q, k_fp8, v_fp8, req_to_token, req_idx, topk_idx, seq_lens, scale
                )
                c_fp8 = cos_sim(out_fp8, ref_fp8)
                diff_fp8 = float((out_fp8.float() - ref_fp8.float()).abs().max().item())
                assert c_fp8 >= 0.9999 and diff_fp8 < 1e-2, f"QSA {tag} B={B} cos={c_fp8} diff={diff_fp8}"
                t_fp8_w2 = bench_cold_us(
                    lambda: sm80_qsa_paged_sparse_decode(
                        q, k_fp8, v_fp8, req_to_token, req_idx, topk_idx, seq_lens, scale, num_splits=32, warps_per_cta=2
                    )
                )
                print(
                    f"    [{tag} B={B}] cos_vs_deq={c_fp8:.6f} max_diff={diff_fp8:.5f} | w2/s32={t_fp8_w2:.1f}us (vs bf16 {t_new_w2_32:.1f}us)"
                )


if __name__ == "__main__":
    torch.manual_seed(42)
    test_and_bench_linears()
    test_and_bench_mtp_moe()
    test_and_bench_hc_mix()
    test_and_bench_qsa()
    print("\nALL QWEN4 SM80 KERNEL UNIT TESTS & BENCHMARKS PASSED!")
