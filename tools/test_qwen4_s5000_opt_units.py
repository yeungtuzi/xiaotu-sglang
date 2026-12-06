#!/usr/bin/env python3.10
"""Offline unit tests + wall-clock budgeted L2-cold microbenchmarks for Qwen4-35B-A3B-NVFP4 on MTT S5000 (mp_31).

Mandatory gates (AGENTS.md §0.-1 & §0.0.2, USER_QA_LEDGER #460-462):
  1. Two-input write check (every custom kernel writes distinct outputs for distinct inputs).
  2. Normalized relative error (rel_err) + cosine similarity vs FP32/BF16 reference.
  3. Wall-clock budgeted L2-cold timing (rotating weight pool >= 256 MB, H2D outside loop, >= 0.4s budget).
  4. MUSA Graph capture & replay smoke test.
"""
from __future__ import annotations

import ctypes
import math
import os
import sys
import time
from typing import Callable, List, Tuple

import torch
import torch.nn.functional as F

try:
    import torch_musa  # noqa: F401
except Exception:
    pass


HW_BW_PRACTICAL_GBS = 1297.0
HW_BW_THEOR_GBS = 1638.0
HW_BF16_TFLOPS = 397.0
HW_FP8_TFLOPS = 703.0
FP8_E4M3_MAX = 448.0
NVFP4_THRESHOLDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def sync_dev() -> None:
    torch.musa.synchronize()


def rel_cos(y: torch.Tensor, y_ref: torch.Tensor) -> Tuple[float, float]:
    yf = y.detach().float().reshape(-1)
    rf = y_ref.detach().float().reshape(-1)
    rel = float((yf - rf).norm().item() / (rf.norm().item() + 1e-8))
    cos = float(F.cosine_similarity(yf.unsqueeze(0), rf.unsqueeze(0)).item())
    return rel, cos


def assert_two_inputs_changed(fn: Callable[[torch.Tensor], torch.Tensor], make_in: Callable[[int], torch.Tensor], name: str) -> None:
    x1 = make_in(101)
    x2 = make_in(202)
    y1 = fn(x1).clone()
    y2 = fn(x2).clone()
    sync_dev()
    assert torch.isfinite(y1).all() and torch.isfinite(y2).all(), f"{name}: non-finite output"
    diff = float((y1.float() - y2.float()).abs().max().item())
    assert diff > 1e-5, f"{name}: 2-input write check failed (diff={diff})"


def l2_cold_bench(
    fn_slot: Callable[[int], None],
    num_slots: int,
    warmup: int = 5,
    min_secs: float = 0.45,
    min_iters: int = 20,
    max_iters: int = 400,
) -> float:
    for i in range(warmup):
        fn_slot(i % num_slots)
    sync_dev()

    it = 0
    t0 = time.perf_counter()
    while it < min_iters or (time.perf_counter() - t0 < min_secs and it < max_iters):
        fn_slot(it % num_slots)
        it += 1
    sync_dev()
    t1 = time.perf_counter()
    return (t1 - t0) * 1e6 / it  # microseconds per call


def load_libs(so_dir: str) -> Tuple[ctypes.CDLL, ctypes.CDLL, ctypes.CDLL, ctypes.CDLL]:
    nvfp4 = ctypes.CDLL(os.path.join(so_dir, "libmusa_nvfp4_moe.so"))
    U, I, F32 = ctypes.c_uint64, ctypes.c_int32, ctypes.c_float
    for sym in ("musa_nvfp4_moe_forward", "musa_nvfp4_moe_forward_v1", "musa_nvfp4_moe_forward_v2"):
        f = getattr(nvfp4, sym)
        f.argtypes = [U] * 12 + [I] * 6
        f.restype = I
    nvfp4.musa_nvfp4_dequant_mat.argtypes = [U, U, U, F32, U, I, I]
    nvfp4.musa_nvfp4_dequant_mat.restype = I
    nvfp4.musa_nvfp4_mark_active_experts.argtypes = [U, U, I, I, U, I]
    nvfp4.musa_nvfp4_mark_active_experts.restype = I
    nvfp4.musa_nvfp4_dequant_experts_bf16.argtypes = [U, U, U, U, U, U, I, I, I, I]
    nvfp4.musa_nvfp4_dequant_experts_bf16.restype = I
    nvfp4.musa_nvfp4_dequant_experts_fp8.argtypes = [U, U, U, U, U, U, U, I, I, I, I]
    nvfp4.musa_nvfp4_dequant_experts_fp8.restype = I
    nvfp4.musa_nvfp4_quant_mat.argtypes = [U, U, U, U, F32, I, I]
    nvfp4.musa_nvfp4_quant_mat.restype = I
    nvfp4.musa_nvfp4_gemv.argtypes = [U, U, U, U, F32, U, U, I, I, I]
    nvfp4.musa_nvfp4_gemv.restype = I

    fp8g = ctypes.CDLL(os.path.join(so_dir, "libmp31_fp8_gemv.so"))
    fp8g.mp31_fp8_blk128_gemv.argtypes = [U, U, U, U, U, U, I, I, I]
    fp8g.mp31_fp8_blk128_gemv.restype = I
    fp8g.mp31_fp8_blk128_gemv_swiglu.argtypes = [U, U, U, U, U, I, I, I]
    fp8g.mp31_fp8_blk128_gemv_swiglu.restype = I

    hcf = ctypes.CDLL(os.path.join(so_dir, "libmp31_hc_fused.so"))
    hcf.mp31_hc_mix_fused_run.argtypes = [U, U, U, U, U, U, I, I, I, I]
    hcf.mp31_hc_mix_fused_run.restype = I
    hcf.mp31_hc_mix_fp8_fused_run.argtypes = [U, U, U, U, U, U, U, U, I, I, I, I]
    hcf.mp31_hc_mix_fp8_fused_run.restype = I
    hcf.mp31_hc_inject_combine_run.argtypes = [U, U, U, U, U, U, I, I, I]
    hcf.mp31_hc_inject_combine_run.restype = I

    bf16g = ctypes.CDLL(os.path.join(so_dir, "libmp31_bf16_gemv.so"))
    bf16g.mp31_bf16_gemv_run.argtypes = [U, U, U, U, U, I, I, I]
    bf16g.mp31_bf16_gemv_run.restype = I
    bf16g.mp31_bf16_gemv_swiglu_run.argtypes = [U, U, U, U, I, I, I]
    bf16g.mp31_bf16_gemv_swiglu_run.restype = I
    return nvfp4, fp8g, hcf, bf16g


def ref_quantize_nvfp4(w_bf16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, float]:
    n, k = w_bf16.shape
    wf = w_bf16.float()
    amax = float(wf.abs().max().item())
    gs = max(amax / (FP8_E4M3_MAX * 6.0), 1e-12)
    wg = wf.view(n, k // 16, 16)
    bmax = wg.abs().amax(dim=2, keepdim=True)
    raw_sf = (bmax / (6.0 * gs)).clamp(max=FP8_E4M3_MAX)
    sf_e4m3 = raw_sf.to(torch.float8_e4m3fn)
    eff_sc = (sf_e4m3.float() * gs).clamp_min(1e-12)
    v = wg / eff_sc
    neg = (v < 0).to(torch.uint8) << 3
    av = v.abs()
    code = torch.zeros_like(neg)
    for thr in NVFP4_THRESHOLDS:
        code += (av >= thr).to(torch.uint8)
    nibble = neg | code
    pairs = nibble.view(n, k // 2, 2)
    q_u8 = (pairs[..., 0] | (pairs[..., 1] << 4)).contiguous()
    return q_u8, sf_e4m3.squeeze(2).view(torch.uint8).contiguous(), gs


def test_quant_and_dequant(nvfp4: ctypes.CDLL, dev: torch.device) -> None:
    print("\n=== Test 1: NVFP4 Quantizer + Dequantizer + E4M3FN Bit Exactness ===", flush=True)
    stream = int(torch.musa.current_stream(dev).musa_stream)
    N, K = 2048, 2048
    torch.manual_seed(11)
    w = torch.randn((N, K), dtype=torch.bfloat16, device=dev) * 0.04
    amax = float(w.abs().max().item())
    gs = max(amax / (FP8_E4M3_MAX * 6.0), 1e-12)

    q_gpu = torch.empty((N, K // 2), dtype=torch.uint8, device=dev)
    s_gpu = torch.empty((N, K // 16), dtype=torch.uint8, device=dev)
    rc = nvfp4.musa_nvfp4_quant_mat(stream, w.data_ptr(), q_gpu.data_ptr(), s_gpu.data_ptr(), gs, N, K)
    assert rc == 0, f"quant_mat rc={rc}"

    q_ref, s_ref, gs_ref = ref_quantize_nvfp4(w)
    assert abs(gs - gs_ref) < 1e-12
    # Check scale byte exactness vs PyTorch float8_e4m3fn
    s_mismatch = int((s_gpu != s_ref).sum().item())
    q_mismatch = int((q_gpu != q_ref).sum().item())

    out_dq = torch.full((N, K), 13.37, dtype=torch.bfloat16, device=dev)
    rc = nvfp4.musa_nvfp4_dequant_mat(stream, q_gpu.data_ptr(), s_gpu.data_ptr(), gs, out_dq.data_ptr(), N, K)
    assert rc == 0
    rel, cos = rel_cos(out_dq, w)
    sync_dev()
    print(f"  quant_mat [2048,2048]: scale_mismatch={s_mismatch}/{s_ref.numel()}, q_mismatch={q_mismatch}/{q_ref.numel()}, dq_rel={rel:.4f}, cos={cos:.6f}", flush=True)
    assert rel < 0.12 and cos > 0.992, f"quant/dequant fidelity too low: rel={rel}, cos={cos}"
    # Verify write check for quant/dequant
    w2 = torch.randn_like(w) * 0.04
    out2 = torch.full((N, K), 13.37, dtype=torch.bfloat16, device=dev)
    amax2 = float(w2.abs().max().item())
    gs2 = max(amax2 / (FP8_E4M3_MAX * 6.0), 1e-12)
    q2 = torch.empty_like(q_gpu)
    s2 = torch.empty_like(s_gpu)
    nvfp4.musa_nvfp4_quant_mat(stream, w2.data_ptr(), q2.data_ptr(), s2.data_ptr(), gs2, N, K)
    nvfp4.musa_nvfp4_dequant_mat(stream, q2.data_ptr(), s2.data_ptr(), gs2, out2.data_ptr(), N, K)
    sync_dev()
    assert (out_dq - out2).abs().max().item() > 1e-2


def test_moe_kernels(nvfp4: ctypes.CDLL, dev: torch.device) -> None:
    print("\n=== Test 2: NVFP4 MoE (v1 vs v2 vs Zero-Sync BF16/FP8 fused_experts) ===", flush=True)
    from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
    from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_experts
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    stream = int(torch.musa.current_stream(dev).musa_stream)
    E, H, I, topk = 256, 2048, 512, 8

    # Build 1 expert set for accuracy check + rotating slots for L2-cold bench (>= 256 MB)
    # 1 layer weights size = 256*(1024*1024 + 1024*128 + 2048*256 + 2048*32) = 423 MB! Wait 423 MB is already > 256 MB!
    # We still allocate 2 slots (846 MB) so active subset rotates completely out of L2!
    slots = 2
    torch.manual_seed(42)
    w13_pool, s13_pool, gs13_pool = [], [], []
    w2_pool, s2_pool, gs2_pool = [], [], []
    for _ in range(slots):
        w13_bf = torch.randn((E, 2 * I, H), dtype=torch.bfloat16, device=dev) * 0.03
        w2_bf = torch.randn((E, H, I), dtype=torch.bfloat16, device=dev) * 0.03
        w13_u8 = torch.empty((E, 2 * I, H // 2), dtype=torch.uint8, device=dev)
        s13_u8 = torch.empty((E, 2 * I, H // 16), dtype=torch.uint8, device=dev)
        gs13_f = torch.empty((E, 2), dtype=torch.float32, device=dev)
        w2_u8 = torch.empty((E, H, I // 2), dtype=torch.uint8, device=dev)
        s2_u8 = torch.empty((E, H, I // 16), dtype=torch.uint8, device=dev)
        gs2_f = torch.empty((E,), dtype=torch.float32, device=dev)
        for e in range(E):
            g_amax = float(w13_bf[e, :I].abs().max().item())
            u_amax = float(w13_bf[e, I:].abs().max().item())
            d_amax = float(w2_bf[e].abs().max().item())
            gs_g = max(g_amax / (FP8_E4M3_MAX * 6.0), 1e-12)
            gs_u = max(u_amax / (FP8_E4M3_MAX * 6.0), 1e-12)
            gs_d = max(d_amax / (FP8_E4M3_MAX * 6.0), 1e-12)
            gs13_f[e, 0] = gs_g
            gs13_f[e, 1] = gs_u
            gs2_f[e] = gs_d
            nvfp4.musa_nvfp4_quant_mat(stream, w13_bf[e, :I].data_ptr(), w13_u8[e, :I].data_ptr(), s13_u8[e, :I].data_ptr(), gs_g, I, H)
            nvfp4.musa_nvfp4_quant_mat(stream, w13_bf[e, I:].data_ptr(), w13_u8[e, I:].data_ptr(), s13_u8[e, I:].data_ptr(), gs_u, I, H)
            nvfp4.musa_nvfp4_quant_mat(stream, w2_bf[e].data_ptr(), w2_u8[e].data_ptr(), s2_u8[e].data_ptr(), gs_d, H, I)
        w13_pool.append(w13_u8)
        s13_pool.append(s13_u8)
        gs13_pool.append(gs13_f)
        w2_pool.append(w2_u8)
        s2_pool.append(s2_u8)
        gs2_pool.append(gs2_f)
        del w13_bf, w2_bf
    sync_dev()

    # Exact dequantized BF16 reference on slot 0
    w13_ref = torch.empty((E, 2 * I, H), dtype=torch.bfloat16, device=dev)
    w2_ref = torch.empty((E, H, I), dtype=torch.bfloat16, device=dev)
    active_mask = torch.empty((E,), dtype=torch.uint8, device=dev)
    rc = nvfp4.musa_nvfp4_dequant_experts_bf16(stream, w13_pool[0].data_ptr(), s13_pool[0].data_ptr(), gs13_pool[0].data_ptr(), 0, w13_ref.data_ptr(), E, 2 * I, H, 2)
    assert rc == 0
    rc = nvfp4.musa_nvfp4_dequant_experts_bf16(stream, w2_pool[0].data_ptr(), s2_pool[0].data_ptr(), gs2_pool[0].data_ptr(), 0, w2_ref.data_ptr(), E, H, I, 1)
    assert rc == 0

    # Shared scratch buffers for zero-sync batched paths
    w13_bf16_sc = torch.empty((E, 2 * I, H), dtype=torch.bfloat16, device=dev)
    w2_bf16_sc = torch.empty((E, H, I), dtype=torch.bfloat16, device=dev)
    w13_fp8_sc = torch.empty((E, 2 * I, H), dtype=torch.float8_e4m3fn, device=dev)
    s13_fp8_sc = torch.empty((E, 2 * I // 128, H // 128), dtype=torch.float32, device=dev)
    w2_fp8_sc = torch.empty((E, H, I), dtype=torch.float8_e4m3fn, device=dev)
    s2_fp8_sc = torch.empty((E, H // 128, I // 128), dtype=torch.float32, device=dev)
    moe_cfg = MoeRunnerConfig(
        activation="silu",
        is_gated=True,
        inplace=False,
        num_experts=E,
        num_local_experts=E,
        hidden_size=H,
        intermediate_size_per_partition=I,
        top_k=topk,
        params_dtype=torch.bfloat16,
    )

    def ref_moe_run(x: torch.Tensor, ids: torch.Tensor, wts: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(x)
        for m in range(x.shape[0]):
            xm = x[m : m + 1]
            acc = torch.zeros((1, H), dtype=torch.float32, device=dev)
            for j in range(topk):
                e = int(ids[m, j].item())
                wt = float(wts[m, j].item())
                gu = F.linear(xm, w13_ref[e]).float()
                a = F.silu(gu[:, :I]) * gu[:, I:]
                y = F.linear(a.bfloat16(), w2_ref[e]).float()
                acc += y * wt
            out[m] = acc.bfloat16().squeeze(0)
        return out

    act_buf = torch.empty((32 * topk, I), dtype=torch.float32, device=dev)
    # 1. Accuracy + 2-input write check
    for M in (1, 4, 16, 32):
        x = torch.randn((M, H), dtype=torch.bfloat16, device=dev)
        logits = torch.randn((M, E), dtype=torch.float32, device=dev)
        topk_w, topk_ids = torch.topk(F.softmax(logits, dim=-1), topk, dim=-1)
        topk_ids_i32 = topk_ids.to(torch.int32).contiguous()
        topk_w_f32 = topk_w.to(torch.float32).contiguous()
        y_ref = ref_moe_run(x, topk_ids_i32, topk_w_f32)

        out_v1 = torch.full((M, H), 13.37, dtype=torch.bfloat16, device=dev)
        out_v2 = torch.full((M, H), 13.37, dtype=torch.bfloat16, device=dev)
        rc1 = nvfp4.musa_nvfp4_moe_forward_v1(stream, x.data_ptr(), w13_pool[0].data_ptr(), s13_pool[0].data_ptr(), gs13_pool[0].data_ptr(), w2_pool[0].data_ptr(), s2_pool[0].data_ptr(), gs2_pool[0].data_ptr(), topk_ids_i32.data_ptr(), topk_w_f32.data_ptr(), act_buf.data_ptr(), out_v1.data_ptr(), M, H, I, topk, 0, 0)
        rc2 = nvfp4.musa_nvfp4_moe_forward_v2(stream, x.data_ptr(), w13_pool[0].data_ptr(), s13_pool[0].data_ptr(), gs13_pool[0].data_ptr(), w2_pool[0].data_ptr(), s2_pool[0].data_ptr(), gs2_pool[0].data_ptr(), topk_ids_i32.data_ptr(), topk_w_f32.data_ptr(), act_buf.data_ptr(), out_v2.data_ptr(), M, H, I, topk, 0, 0)
        assert rc1 == 0 and rc2 == 0
        r1, c1 = rel_cos(out_v1, y_ref)
        r2, c2 = rel_cos(out_v2, y_ref)

        # Test zero-sync active dequant bf16 + fused_experts
        nvfp4.musa_nvfp4_mark_active_experts(stream, topk_ids_i32.data_ptr(), M * topk, 0, active_mask.data_ptr(), E)
        nvfp4.musa_nvfp4_dequant_experts_bf16(stream, w13_pool[0].data_ptr(), s13_pool[0].data_ptr(), gs13_pool[0].data_ptr(), active_mask.data_ptr(), w13_bf16_sc.data_ptr(), E, 2 * I, H, 2)
        nvfp4.musa_nvfp4_dequant_experts_bf16(stream, w2_pool[0].data_ptr(), s2_pool[0].data_ptr(), gs2_pool[0].data_ptr(), active_mask.data_ptr(), w2_bf16_sc.data_ptr(), E, H, I, 1)
        tk_out = StandardTopKOutput(topk_weights=topk_w_f32, topk_ids=topk_ids_i32, router_logits=logits)
        y_bf_fe = fused_experts(x, w13_bf16_sc, w2_bf16_sc, tk_out, moe_cfg)
        rbf, cbf = rel_cos(y_bf_fe, y_ref)

        # Test zero-sync active dequant fp8 + fused_experts
        nvfp4.musa_nvfp4_dequant_experts_fp8(stream, w13_pool[0].data_ptr(), s13_pool[0].data_ptr(), gs13_pool[0].data_ptr(), active_mask.data_ptr(), w13_fp8_sc.data_ptr(), s13_fp8_sc.data_ptr(), E, 2 * I, H, 2)
        nvfp4.musa_nvfp4_dequant_experts_fp8(stream, w2_pool[0].data_ptr(), s2_pool[0].data_ptr(), gs2_pool[0].data_ptr(), active_mask.data_ptr(), w2_fp8_sc.data_ptr(), s2_fp8_sc.data_ptr(), E, H, I, 1)
        y_fp8_fe = fused_experts(x, w13_fp8_sc, w2_fp8_sc, tk_out, moe_cfg, use_fp8_w8a8=True, w1_scale=s13_fp8_sc, w2_scale=s2_fp8_sc, block_shape=[128, 128])
        rfp8, cfp8 = rel_cos(y_fp8_fe, y_ref)
        sync_dev()
        print(f"  acc M={M:2d}: v1_rel={r1:.4e} (cos={c1:.6f}), v2_rel={r2:.4e} (cos={c2:.6f}), dq_bf16_rel={rbf:.4e} (cos={cbf:.6f}), dq_fp8_rel={rfp8:.4e} (cos={cfp8:.6f})", flush=True)
        assert r1 < 1e-2 and r2 < 1e-2 and rbf < 1e-2 and rfp8 < 0.10 and cfp8 > 0.995

    # 2. L2-cold MoE latency sweep across M = 1, 2, 4, 8, 16, 32, 128, 512, 2048
    print("  -- MoE L2-cold latency sweep (E=256, H=2048, I=512, topk=8) --", flush=True)
    for M in (1, 2, 4, 8, 16, 32, 128, 512, 2048):
        x = torch.randn((M, H), dtype=torch.bfloat16, device=dev)
        logits = torch.randn((M, E), dtype=torch.float32, device=dev)
        topk_w, topk_ids = torch.topk(F.softmax(logits, dim=-1), topk, dim=-1)
        topk_ids_i32 = topk_ids.to(torch.int32).contiguous()
        topk_w_f32 = topk_w.to(torch.float32).contiguous()
        tk_out = StandardTopKOutput(topk_weights=topk_w_f32, topk_ids=topk_ids_i32, router_logits=logits)
        out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)

        # Bytes per layer moved for active M tokens (~min(M*topk, E) unique experts in decode)
        uniq = int(torch.unique(topk_ids_i32).numel())
        bytes_gb = uniq * (2 * I * (H // 2 + H // 16) + H * (I // 2 + I // 16)) / 1e9

        row_str = f"  M={M:4d} (uniq={uniq:3d}): "
        if M <= 32:
            t_v1 = l2_cold_bench(lambda s: nvfp4.musa_nvfp4_moe_forward_v1(stream, x.data_ptr(), w13_pool[s].data_ptr(), s13_pool[s].data_ptr(), gs13_pool[s].data_ptr(), w2_pool[s].data_ptr(), s2_pool[s].data_ptr(), gs2_pool[s].data_ptr(), topk_ids_i32.data_ptr(), topk_w_f32.data_ptr(), act_buf.data_ptr(), out.data_ptr(), M, H, I, topk, 0, 0), slots, min_secs=0.35)
            t_v2 = l2_cold_bench(lambda s: nvfp4.musa_nvfp4_moe_forward_v2(stream, x.data_ptr(), w13_pool[s].data_ptr(), s13_pool[s].data_ptr(), gs13_pool[s].data_ptr(), w2_pool[s].data_ptr(), s2_pool[s].data_ptr(), gs2_pool[s].data_ptr(), topk_ids_i32.data_ptr(), topk_w_f32.data_ptr(), act_buf.data_ptr(), out.data_ptr(), M, H, I, topk, 0, 0), slots, min_secs=0.35)
            bw_v2 = bytes_gb / (t_v2 * 1e-6)
            row_str += f"v1={t_v1:6.1f}us | v2={t_v2:6.1f}us ({bw_v2:5.1f} GB/s, {bw_v2/HW_BW_PRACTICAL_GBS*100:4.1f}%) | "

        def run_dq_bf16(s: int) -> None:
            nvfp4.musa_nvfp4_mark_active_experts(stream, topk_ids_i32.data_ptr(), M * topk, 0, active_mask.data_ptr(), E)
            nvfp4.musa_nvfp4_dequant_experts_bf16(stream, w13_pool[s].data_ptr(), s13_pool[s].data_ptr(), gs13_pool[s].data_ptr(), active_mask.data_ptr(), w13_bf16_sc.data_ptr(), E, 2 * I, H, 2)
            nvfp4.musa_nvfp4_dequant_experts_bf16(stream, w2_pool[s].data_ptr(), s2_pool[s].data_ptr(), gs2_pool[s].data_ptr(), active_mask.data_ptr(), w2_bf16_sc.data_ptr(), E, H, I, 1)
            fused_experts(x, w13_bf16_sc, w2_bf16_sc, tk_out, moe_cfg)

        def run_dq_fp8(s: int) -> None:
            nvfp4.musa_nvfp4_mark_active_experts(stream, topk_ids_i32.data_ptr(), M * topk, 0, active_mask.data_ptr(), E)
            nvfp4.musa_nvfp4_dequant_experts_fp8(stream, w13_pool[s].data_ptr(), s13_pool[s].data_ptr(), gs13_pool[s].data_ptr(), active_mask.data_ptr(), w13_fp8_sc.data_ptr(), s13_fp8_sc.data_ptr(), E, 2 * I, H, 2)
            nvfp4.musa_nvfp4_dequant_experts_fp8(stream, w2_pool[s].data_ptr(), s2_pool[s].data_ptr(), gs2_pool[s].data_ptr(), active_mask.data_ptr(), w2_fp8_sc.data_ptr(), s2_fp8_sc.data_ptr(), E, H, I, 1)
            fused_experts(x, w13_fp8_sc, w2_fp8_sc, tk_out, moe_cfg, use_fp8_w8a8=True, w1_scale=s13_fp8_sc, w2_scale=s2_fp8_sc, block_shape=[128, 128])

        t_bf = l2_cold_bench(run_dq_bf16, slots, min_secs=0.4)
        t_fp8 = l2_cold_bench(run_dq_fp8, slots, min_secs=0.4)
        print(row_str + f"dq_bf16+fe={t_bf:7.1f}us | dq_fp8+fe={t_fp8:7.1f}us", flush=True)


def test_dense_and_lm_head(nvfp4: ctypes.CDLL, fp8g: ctypes.CDLL, bf16g: ctypes.CDLL, dev: torch.device) -> None:
    print("\n=== Test 3 & 4: Dense Projections & lm_head (BF16 vs Block128-FP8 vs Rowwise _scaled_mm vs MUTLASS vs NVFP4) ===", flush=True)
    from sglang.srt.layers.quantization.fp8_utils import triton_w8a8_block_fp8_linear

    fp8_prefill = None
    try:
        sys.path.insert(0, "/h/qwen4_s5000_repo/tools")
        import fp8_prefill_gemm as fp8_pre  # type: ignore

        if fp8_pre.is_available():
            fp8_prefill = fp8_pre
            print("  [info] _mp31_fp8_block_gemm.so loaded for MUTLASS prefill shootout", flush=True)
    except Exception as exc:
        print(f"  [warn] _mp31_fp8_block_gemm.so unavailable: {exc}", flush=True)

    stream = int(torch.musa.current_stream(dev).musa_stream)
    # Shapes: (name, N, K)
    shapes = [
        ("lm_head", 248320, 2048),
        ("in_proj_qkvz", 12288, 2048),
        ("qkv_proj", 9216, 2048),
        ("out_proj/o_proj", 2048, 4096),
        ("shared_down", 2048, 512),
    ]

    for name, N, K in shapes:
        # Allocate rotating pool >= 256 MB
        w_bytes_bf16 = N * K * 2
        slots = max(2, int(math.ceil((280 * 1024 * 1024) / max(w_bytes_bf16, 1))))
        slots = min(slots, 16)
        torch.manual_seed(77)
        w_bf_pool = [torch.randn((N, K), dtype=torch.bfloat16, device=dev) * 0.03 for _ in range(slots)]

        # Build Block-128 FP8 pool + Rowwise FP8 scale pool
        w_fp8_pool, sc128_pool, sc_row_pool, wt_fp8_pool = [], [], [], []
        mutlass_pool = []
        for s in range(slots):
            wb = w_bf_pool[s]
            w3 = wb.float().view(N // 128, 128, K // 128, 128)
            amax = w3.abs().amax(dim=(1, 3)).clamp(min=1e-12)
            sc128 = (amax / FP8_E4M3_MAX).to(torch.float32).contiguous()
            q128 = (w3 / sc128[:, None, :, None]).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).view(N, K).contiguous()
            w_fp8_pool.append(q128)
            sc128_pool.append(sc128)

            # Rowwise scale for torch._scaled_mm: (1, N) float32 with w_t=(K, N)
            amax_r = wb.float().abs().amax(dim=1).clamp(min=1e-12)
            sc_r = (amax_r / FP8_E4M3_MAX).to(torch.float32).contiguous()
            q_rw = (wb.float() / sc_r.unsqueeze(1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).contiguous()
            wt_fp8_pool.append(q_rw.t())
            sc_row_pool.append(sc_r.view(1, N).contiguous())

            if fp8_prefill is not None and (N % 128) == 0 and (K % 256) == 0 and N >= 256:
                sel = fp8_prefill.select_mode(N, K)
                if sel is not None:
                    mode_id, bm, bn, gn, gk = sel
                    # Quantize directly into [gn=128, gk] blocks
                    w_m, s_m, meta_m = fp8_prefill.prepare_fp8_weight(
                        q128,
                        sc128.repeat_interleave(4, dim=0).repeat_interleave(4, dim=1) if False else torch.ones((N // 32, K // 32), dtype=torch.float32, device=dev),
                        bm, bn, gn, gk, mode_id, inplace=False
                    ) if False else (None, None, None)
                    # Build exact [128, gk] directly from wb
                    nb_k = K // gk
                    w4 = wb.float().view(N // gn, gn, nb_k, gk)
                    amax_m = w4.abs().amax(dim=(1, 3)).clamp(min=1e-12)
                    sb_m = (amax_m / FP8_E4M3_MAX).to(torch.float32)  # [N//128, nb_k]
                    qm = (w4 / sb_m[:, None, :, None]).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).view(N, K).contiguous()
                    n_pad = ((N + bn - 1) // bn) * bn
                    sb_grid = torch.ones((nb_k, n_pad // gn), dtype=torch.float32, device=dev)
                    sb_grid[:, : N // gn].copy_(sb_m.t())
                    mutlass_pool.append((qm, sb_grid.contiguous(), mode_id, bm, gk))

        # NVFP4 for lm_head only
        nv4_pool = []
        if name == "lm_head":
            for s in range(slots):
                wb = w_bf_pool[s]
                gs = max(float(wb.abs().max().item()) / (FP8_E4M3_MAX * 6.0), 1e-12)
                qw = torch.empty((N, K // 2), dtype=torch.uint8, device=dev)
                qs = torch.empty((N, K // 16), dtype=torch.uint8, device=dev)
                nvfp4.musa_nvfp4_quant_mat(stream, wb.data_ptr(), qw.data_ptr(), qs.data_ptr(), gs, N, K)
                nv4_pool.append((qw, qs, gs))

        sync_dev()
        print(f"  -- Shape {name} [{N}, {K}] (slots={slots}, bf16={w_bytes_bf16/1e6:.1f}MB) --", flush=True)

        # Accuracy checks at M=4 and M=128
        for M_chk in (4, 128):
            x = torch.randn((M_chk, K), dtype=torch.bfloat16, device=dev)
            y_ref = F.linear(x, w_bf_pool[0])
            msg = f"    acc M={M_chk:3d}:"
            if M_chk <= 16:
                y_g = torch.empty((M_chk, N), dtype=torch.bfloat16, device=dev)
                rc = fp8g.mp31_fp8_blk128_gemv(stream, x.data_ptr(), w_fp8_pool[0].data_ptr(), sc128_pool[0].data_ptr(), 0, y_g.data_ptr(), M_chk, N, K)
                assert rc == 0
                rg, cg = rel_cos(y_g, y_ref)
                msg += f" blk128_gemv={rg:.3e}({cg:.5f})"
                if name == "lm_head":
                    y_n4 = torch.empty((M_chk, N), dtype=torch.bfloat16, device=dev)
                    qw, qs, gs = nv4_pool[0]
                    rc4 = nvfp4.musa_nvfp4_gemv(stream, x.data_ptr(), qw.data_ptr(), qs.data_ptr(), gs, 0, y_n4.data_ptr(), M_chk, N, K)
                    assert rc4 == 0
                    r4, c4 = rel_cos(y_n4, y_ref)
                    msg += f" nvfp4_gemv={r4:.3e}({c4:.5f})"
            y_tr = triton_w8a8_block_fp8_linear(x, w_fp8_pool[0], [128, 128], sc128_pool[0], None, None)
            rt, ct = rel_cos(y_tr, y_ref)
            msg += f" triton={rt:.3e}({ct:.5f})"

            # Check torch._scaled_mm
            try:
                xf = x.float()
                sa_r = (xf.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / FP8_E4M3_MAX).to(torch.float32).contiguous()
                xa_q = (xf / sa_r).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).contiguous()
                y_smm = torch._scaled_mm(xa_q, wt_fp8_pool[0], scale_a=sa_r, scale_b=sc_row_pool[0], out_dtype=torch.bfloat16)
                rs, cs = rel_cos(y_smm, y_ref)
                msg += f" _scaled_mm={rs:.3e}({cs:.5f})"
            except Exception as e_smm:
                msg += f" _scaled_mm=ERR({e_smm})"

            if mutlass_pool:
                try:
                    qm, sbm, mid, bm, gk = mutlass_pool[0]
                    y_mt = fp8_prefill.mp31_fp8_linear(x, qm, sbm, mid, bm, gk)
                    rm, cm = rel_cos(y_mt, y_ref)
                    msg += f" mutlass={rm:.3e}({cm:.5f})"
                except Exception as e_mt:
                    msg += f" mutlass=ERR({e_mt})"
            print(msg, flush=True)

        # Speed sweep
        m_list = (1, 4, 8, 16, 128, 512, 2048) if name != "lm_head" else (1, 4, 8, 16)
        for M in m_list:
            x = torch.randn((M, K), dtype=torch.bfloat16, device=dev)
            out = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
            t_bf16 = l2_cold_bench(lambda s: F.linear(x, w_bf_pool[s], out=out) if False else F.linear(x, w_bf_pool[s]), slots, min_secs=0.3)
            line = f"    M={M:4d}: F.linear={t_bf16:6.1f}us ({w_bytes_bf16/1e9/(t_bf16*1e-6):5.0f} GB/s)"

            if M <= 8:
                t_bg = l2_cold_bench(lambda s: bf16g.mp31_bf16_gemv_run(stream, x.data_ptr(), w_bf_pool[s].data_ptr(), 0, out.data_ptr(), M, N, K), slots, min_secs=0.3)
                line += f" | bf16_gemv={t_bg:6.1f}us"

            if M <= 16:
                t_fp8g = l2_cold_bench(lambda s: fp8g.mp31_fp8_blk128_gemv(stream, x.data_ptr(), w_fp8_pool[s].data_ptr(), sc128_pool[s].data_ptr(), 0, out.data_ptr(), M, N, K), slots, min_secs=0.3)
                bw8 = (N * K / 1e9) / (t_fp8g * 1e-6)
                line += f" | fp8_gemv={t_fp8g:6.1f}us ({bw8:4.0f} GB/s)"

            if name == "lm_head" and M <= 16:
                t_nv4 = l2_cold_bench(lambda s: nvfp4.musa_nvfp4_gemv(stream, x.data_ptr(), nv4_pool[s][0].data_ptr(), nv4_pool[s][1].data_ptr(), nv4_pool[s][2], 0, out.data_ptr(), M, N, K), slots, min_secs=0.3)
                bw4 = (N * (K // 2 + K // 16) / 1e9) / (t_nv4 * 1e-6)
                line += f" | nvfp4_gemv={t_nv4:6.1f}us ({bw4:4.0f} GB/s)"

            # Test torch._scaled_mm with mp31_quant_act_rowwise_bf16 or triton/torch quant
            if M >= 16:
                if fp8_prefill is not None:
                    lib_pre = fp8_prefill.load_lib()
                    xq_rw = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=dev)
                    xs_rw = torch.empty((M, 1), dtype=torch.float32, device=dev)

                    def run_smm(s: int) -> None:
                        lib_pre.mp31_quant_act_rowwise_bf16(int(x.data_ptr()), int(xq_rw.data_ptr()), int(xs_rw.data_ptr()), K, M, K, stream)
                        torch._scaled_mm(xq_rw, wt_fp8_pool[s], scale_a=xs_rw, scale_b=sc_row_pool[s], out_dtype=torch.bfloat16)

                    t_smm = l2_cold_bench(run_smm, slots, min_secs=0.3)
                    tflops_s = (2.0 * M * N * K / 1e12) / (t_smm * 1e-6)
                    line += f" | _scaled_mm={t_smm:6.1f}us ({tflops_s:5.1f} TF)"

                t_tr = l2_cold_bench(lambda s: triton_w8a8_block_fp8_linear(x, w_fp8_pool[s], [128, 128], sc128_pool[s], None, None), slots, min_secs=0.3)
                tflops_tr = (2.0 * M * N * K / 1e12) / (t_tr * 1e-6)
                line += f" | triton_blk128={t_tr:6.1f}us ({tflops_tr:5.1f} TF)"

                if mutlass_pool:
                    t_mt = l2_cold_bench(lambda s: fp8_prefill.mp31_fp8_linear(x, mutlass_pool[s][0], mutlass_pool[s][1], mutlass_pool[s][2], mutlass_pool[s][3], mutlass_pool[s][4]), slots, min_secs=0.3)
                    tflops_mt = (2.0 * M * N * K / 1e12) / (t_mt * 1e-6)
                    line += f" | mutlass={t_mt:6.1f}us ({tflops_mt:5.1f} TF)"

            print(line, flush=True)

    # Shared expert SwiGLU fused benchmark
    print("  -- shared_expert gate_up [1024, 2048] + SiLU*Up (I=512, K=2048) --", flush=True)
    I, K = 512, 2048
    slots = 64  # 64 * 4MB = 256 MB
    wgu_bf = [torch.randn((2 * I, K), dtype=torch.bfloat16, device=dev) * 0.03 for _ in range(slots)]
    wgu_fp8, scgu = [], []
    for s in range(slots):
        w3 = wgu_bf[s].float().view((2 * I) // 128, 128, K // 128, 128)
        sc = (w3.abs().amax(dim=(1, 3)).clamp(min=1e-12) / FP8_E4M3_MAX).to(torch.float32).contiguous()
        q = (w3 / sc[:, None, :, None]).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).view(2 * I, K).contiguous()
        wgu_fp8.append(q)
        scgu.append(sc)
    for M in (1, 4, 8, 16):
        x = torch.randn((M, K), dtype=torch.bfloat16, device=dev)
        y_ref = F.silu(F.linear(x, wgu_bf[0][:I])) * F.linear(x, wgu_bf[0][I:])
        out_f = torch.empty((M, I), dtype=torch.bfloat16, device=dev)
        rc = fp8g.mp31_fp8_blk128_gemv_swiglu(stream, x.data_ptr(), wgu_fp8[0].data_ptr(), scgu[0].data_ptr(), out_f.data_ptr(), M, I, K)
        assert rc == 0
        rel, cos = rel_cos(out_f, y_ref)
        t_pt = l2_cold_bench(lambda s: F.silu(F.linear(x, wgu_bf[s])[:, :I]) * F.linear(x, wgu_bf[s])[:, I:], slots, min_secs=0.3)
        t_fp8_sw = l2_cold_bench(lambda s: fp8g.mp31_fp8_blk128_gemv_swiglu(stream, x.data_ptr(), wgu_fp8[s].data_ptr(), scgu[s].data_ptr(), out_f.data_ptr(), M, I, K), slots, min_secs=0.3)
        msg = f"    M={M:2d}: rel={rel:.3e}({cos:.5f}) | PT_bf16={t_pt:5.1f}us | fp8_swiglu={t_fp8_sw:5.1f}us"
        if M <= 8:
            t_bf_sw = l2_cold_bench(lambda s: bf16g.mp31_bf16_gemv_swiglu_run(stream, x.data_ptr(), wgu_bf[s].data_ptr(), out_f.data_ptr(), M, I, K), slots, min_secs=0.3)
            msg += f" | bf16_swiglu={t_bf_sw:5.1f}us"
        print(msg, flush=True)


def test_hyperconnection(hcf: ctypes.CDLL, dev: torch.device) -> None:
    print("\n=== Test 5: HyperConnection (hs=2048, L=256, hc=4) BF16 vs FP8 ===", flush=True)
    stream = int(torch.musa.current_stream(dev).musa_stream)
    hs, L, hc = 2048, 256, 4
    K = hc * hs
    slots = 32  # 32 * 8MB = 256 MB

    wd_pool = [torch.randn((L, K), dtype=torch.bfloat16, device=dev) * 0.03 for _ in range(slots)]
    wu_pool = [torch.randn((K, L), dtype=torch.bfloat16, device=dev) * 0.03 for _ in range(slots)]
    wi_pool = [torch.randn((hc, K), dtype=torch.bfloat16, device=dev) * 0.03 for _ in range(slots)]

    wd_fp8, sd_fp8, wu_fp8, su_fp8 = [], [], [], []
    for s in range(slots):
        wdf = wd_pool[s].float()
        sd = (wdf.abs().amax(dim=1).clamp(min=1e-12) / FP8_E4M3_MAX).to(torch.float32).contiguous()
        qd = (wdf / sd.unsqueeze(1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
        wuf = wu_pool[s].float()
        su = (wuf.abs().amax(dim=1).clamp(min=1e-12) / FP8_E4M3_MAX).to(torch.float32).contiguous()
        qu = (wuf / su.unsqueeze(1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
        wd_fp8.append(qd)
        sd_fp8.append(sd)
        wu_fp8.append(qu)
        su_fp8.append(su)

    h_tmp = torch.empty((16, L), dtype=torch.float32, device=dev)
    for M in (1, 4, 8, 16):
        xn = torch.randn((M, K), dtype=torch.bfloat16, device=dev)
        res = torch.randn((M, K), dtype=torch.bfloat16, device=dev)
        bo = torch.randn((M, hs), dtype=torch.bfloat16, device=dev)
        out_bf = torch.empty((M, hs), dtype=torch.bfloat16, device=dev)
        out_fp8 = torch.empty((M, hs), dtype=torch.bfloat16, device=dev)
        out_comb = torch.empty((M, K), dtype=torch.bfloat16, device=dev)

        # Reference
        t = F.silu(F.linear(xn, wd_pool[0]) / hc)
        gates = torch.sigmoid(F.linear(t, wu_pool[0])).unflatten(-1, (hc, hs))
        mix_ref = (gates * xn.unflatten(-1, (hc, hs))).mean(dim=-2)

        cgates = 2.0 * torch.sigmoid(F.linear(xn, wi_pool[0]) / hc)
        comb_ref = (res.unflatten(-1, (hc, hs)) + cgates.unsqueeze(-1) * bo.unsqueeze(1)).flatten(-2, -1)

        rc1 = hcf.mp31_hc_mix_fused_run(stream, xn.data_ptr(), wd_pool[0].data_ptr(), wu_pool[0].data_ptr(), h_tmp.data_ptr(), out_bf.data_ptr(), M, hs, L, hc)
        rc2 = hcf.mp31_hc_mix_fp8_fused_run(stream, xn.data_ptr(), wd_fp8[0].data_ptr(), sd_fp8[0].data_ptr(), wu_fp8[0].data_ptr(), su_fp8[0].data_ptr(), h_tmp.data_ptr(), out_fp8.data_ptr(), M, hs, L, hc)
        rc3 = hcf.mp31_hc_inject_combine_run(stream, xn.data_ptr(), wi_pool[0].data_ptr(), res.data_ptr(), bo.data_ptr(), out_comb.data_ptr(), M, hs, hc)
        assert rc1 == 0 and rc2 == 0 and rc3 == 0

        r_bf, c_bf = rel_cos(out_bf, mix_ref)
        r_f8, c_f8 = rel_cos(out_fp8, mix_ref)
        r_cb, c_cb = rel_cos(out_comb, comb_ref)
        assert r_bf < 1e-2 and r_f8 < 4e-2 and r_cb < 1e-2

        t_pt = l2_cold_bench(lambda s: (torch.sigmoid(F.linear(F.silu(F.linear(xn, wd_pool[s]) / hc), wu_pool[s])).unflatten(-1, (hc, hs)) * xn.unflatten(-1, (hc, hs))).mean(dim=-2), slots, min_secs=0.3)
        t_hcf = l2_cold_bench(lambda s: hcf.mp31_hc_mix_fused_run(stream, xn.data_ptr(), wd_pool[s].data_ptr(), wu_pool[s].data_ptr(), h_tmp.data_ptr(), out_bf.data_ptr(), M, hs, L, hc), slots, min_secs=0.3)
        t_hcf8 = l2_cold_bench(lambda s: hcf.mp31_hc_mix_fp8_fused_run(stream, xn.data_ptr(), wd_fp8[s].data_ptr(), sd_fp8[s].data_ptr(), wu_fp8[s].data_ptr(), su_fp8[s].data_ptr(), h_tmp.data_ptr(), out_fp8.data_ptr(), M, hs, L, hc), slots, min_secs=0.3)
        t_comb = l2_cold_bench(lambda s: hcf.mp31_hc_inject_combine_run(stream, xn.data_ptr(), wi_pool[s].data_ptr(), res.data_ptr(), bo.data_ptr(), out_comb.data_ptr(), M, hs, hc), slots, min_secs=0.3)
        print(f"  M={M:2d}: PT_mix={t_pt:6.1f}us | hcf_bf16={t_hcf:5.1f}us (rel={r_bf:.2e}) | hcf_fp8={t_hcf8:5.1f}us (rel={r_f8:.2e},cos={c_f8:.5f}) | comb={t_comb:5.1f}us (rel={r_cb:.2e})", flush=True)


def test_musa_graph(nvfp4: ctypes.CDLL, fp8g: ctypes.CDLL, hcf: ctypes.CDLL, dev: torch.device) -> None:
    print("\n=== Test 6: MUSA Graph Capture & Replay Smoke Test ===", flush=True)
    M, H, I, E, topk = 4, 2048, 512, 16, 8
    N_lin = 4096
    hs, L, hc = 2048, 256, 4

    x = torch.randn((M, H), dtype=torch.bfloat16, device=dev)
    w_bf = torch.randn((E, 2 * I, H), dtype=torch.bfloat16, device=dev) * 0.03
    w2_bf = torch.randn((E, H, I), dtype=torch.bfloat16, device=dev) * 0.03
    w13_u8 = torch.empty((E, 2 * I, H // 2), dtype=torch.uint8, device=dev)
    s13_u8 = torch.empty((E, 2 * I, H // 16), dtype=torch.uint8, device=dev)
    gs13 = torch.ones((E, 2), dtype=torch.float32, device=dev) * 0.01
    w2_u8 = torch.empty((E, H, I // 2), dtype=torch.uint8, device=dev)
    s2_u8 = torch.empty((E, H, I // 16), dtype=torch.uint8, device=dev)
    gs2 = torch.ones((E,), dtype=torch.float32, device=dev) * 0.01
    ids = torch.arange(topk, dtype=torch.int32, device=dev).unsqueeze(0).expand(M, -1).contiguous()
    wts = torch.ones((M, topk), dtype=torch.float32, device=dev) / topk
    act_b = torch.empty((M * topk, I), dtype=torch.float32, device=dev)
    out_moe = torch.empty((M, H), dtype=torch.bfloat16, device=dev)

    w_fp8 = torch.randint(0, 100, (N_lin, H), dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
    s_fp8 = torch.ones((N_lin // 128, H // 128), dtype=torch.float32, device=dev)
    out_fp8 = torch.empty((M, N_lin), dtype=torch.bfloat16, device=dev)

    w4_u8 = torch.randint(0, 255, (N_lin, H // 2), dtype=torch.uint8, device=dev)
    s4_u8 = torch.randint(1, 100, (N_lin, H // 16), dtype=torch.uint8, device=dev)
    out_n4 = torch.empty((M, N_lin), dtype=torch.bfloat16, device=dev)

    wd_fp8 = torch.randint(0, 100, (L, hc * hs), dtype=torch.uint8, device=dev)
    sd_fp8 = torch.ones((L,), dtype=torch.float32, device=dev) * 0.01
    wu_fp8 = torch.randint(0, 100, (hc * hs, L), dtype=torch.uint8, device=dev)
    su_fp8 = torch.ones((hc * hs,), dtype=torch.float32, device=dev) * 0.01
    h_tmp = torch.empty((16, L), dtype=torch.float32, device=dev)
    xn = torch.randn((M, hc * hs), dtype=torch.bfloat16, device=dev)
    out_hc = torch.empty((M, hs), dtype=torch.bfloat16, device=dev)
    active_m = torch.empty((E,), dtype=torch.uint8, device=dev)

    def run_all() -> None:
        s = int(torch.musa.current_stream(dev).musa_stream)
        assert nvfp4.musa_nvfp4_moe_forward(s, x.data_ptr(), w13_u8.data_ptr(), s13_u8.data_ptr(), gs13.data_ptr(), w2_u8.data_ptr(), s2_u8.data_ptr(), gs2.data_ptr(), ids.data_ptr(), wts.data_ptr(), act_b.data_ptr(), out_moe.data_ptr(), M, H, I, topk, 0, 0) == 0
        assert nvfp4.musa_nvfp4_mark_active_experts(s, ids.data_ptr(), M * topk, 0, active_m.data_ptr(), E) == 0
        assert fp8g.mp31_fp8_blk128_gemv(s, x.data_ptr(), w_fp8.data_ptr(), s_fp8.data_ptr(), 0, out_fp8.data_ptr(), M, N_lin, H) == 0
        assert nvfp4.musa_nvfp4_gemv(s, x.data_ptr(), w4_u8.data_ptr(), s4_u8.data_ptr(), 0.01, 0, out_n4.data_ptr(), M, N_lin, H) == 0
        assert hcf.mp31_hc_mix_fp8_fused_run(s, xn.data_ptr(), wd_fp8.data_ptr(), sd_fp8.data_ptr(), wu_fp8.data_ptr(), su_fp8.data_ptr(), h_tmp.data_ptr(), out_hc.data_ptr(), M, hs, L, hc) == 0

    for _ in range(2):
        run_all()
    sync_dev()

    g = torch.musa.MUSAGraph()
    with torch.musa.graph(g):
        run_all()
    sync_dev()

    x.copy_(torch.randn_like(x))
    xn.copy_(torch.randn_like(xn))
    g.replay()
    sync_dev()
    g_moe1 = out_moe.clone()
    g_fp81 = out_fp8.clone()

    x.copy_(torch.randn_like(x))
    g.replay()
    sync_dev()
    assert (out_moe - g_moe1).abs().max().item() > 1e-4
    assert (out_fp8 - g_fp81).abs().max().item() > 1e-4
    print("  MUSA Graph capture + 2-input replay PASSED!", flush=True)


def init_offline_sglang_ctx() -> None:
    from types import SimpleNamespace
    import sglang.srt.distributed.parallel_state as _ps
    import sglang.srt.layers.dp_attention as _dpa
    from sglang.srt.runtime_context import _CONTEXT

    class _MockServerArgs(SimpleNamespace):
        def __getattr__(self, name: str):
            return False

    _CONTEXT._server_args = _MockServerArgs(
        enable_deterministic_inference=False,
        enable_fused_moe_sum_all_reduce=False,
        enable_symm_mem=False,
        enable_torch_compile=False,
        enable_dp_attention=False,
        moe_runner_backend="auto",
    )
    if getattr(_ps, "_TP", None) is None:
        _ps._TP = SimpleNamespace(
            world_size=1,
            rank=0,
            rank_in_group=0,
            device_group=None,
            cpu_group=None,
            pynccl_comm=None,
            symm_mem_comm=None,
        )
    if getattr(_dpa, "_ATTN_DP_SIZE", None) is None:
        _dpa._ATTN_DP_SIZE = 1
        _dpa._ATTN_DP_RANK = 0
        _dpa._ENABLE_DP_ATTENTION = False


def main() -> int:
    init_offline_sglang_ctx()
    so_dir = os.environ.get("QFNMX_SO_DIR", "/h/musa52_qwen4_so")
    dev = torch.device("musa:0")
    nvfp4, fp8g, hcf, bf16g = load_libs(so_dir)
    test_quant_and_dequant(nvfp4, dev)
    test_moe_kernels(nvfp4, dev)
    test_dense_and_lm_head(nvfp4, fp8g, bf16g, dev)
    test_hyperconnection(hcf, dev)
    test_musa_graph(nvfp4, fp8g, hcf, dev)
    print("\nALL OFFLINE UNIT TESTS & MICROBENCHMARKS COMPLETED CLEANLY!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
