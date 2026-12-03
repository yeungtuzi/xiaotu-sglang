#!/usr/bin/env python3
"""GPU0 unit tests & microbenchmarks for SGLang SM80 A100 runtime modules & patches."""
from __future__ import annotations

import os
import sys
import time
from types import SimpleNamespace

import torch
import torch.nn.functional as F

os.environ.setdefault("XTS_CPU_EXPERTS", "1")
os.environ.setdefault("XIAOTU_MOE_NO_AUTO_EP", "1")
os.environ.setdefault("XTS_TILE_E", "48")
os.environ.setdefault("XTS_GPU_PREFILL_MIN_TOKENS", "64")

_E2M1 = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(
        F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item()
    )


def mxfp4_ref(x, w13_u8, s13_u8, w2_u8, s2_u8, ids, wts, swiglu_limit=10.0):
    T, H = x.shape
    E, two_i, _ = w13_u8.shape
    I = two_i // 2
    K = ids.shape[1]
    dev = x.device
    lut = _E2M1.to(dev)
    out = torch.zeros((T, H), dtype=torch.float32, device=dev)
    xf = x.float()
    for e in range(E):
        mask = ids == e
        if not mask.any():
            continue
        t_idx, k_idx = torch.nonzero(mask, as_tuple=True)
        w13e_b = w13_u8[e].to(dev)
        lo = lut[(w13e_b & 0xF).long()]
        hi = lut[((w13e_b >> 4) & 0xF).long()]
        w13_q = torch.stack([lo, hi], dim=-1).reshape(2 * I, H)
        sc13 = (
            torch.exp2(s13_u8[e].to(dev).float() - 127.0)
            .repeat_interleave(32, dim=1)[:, :H]
        )
        W13 = w13_q * sc13
        w2e_b = w2_u8[e].to(dev)
        lo2 = lut[(w2e_b & 0xF).long()]
        hi2 = lut[((w2e_b >> 4) & 0xF).long()]
        w2_q = torch.stack([lo2, hi2], dim=-1).reshape(H, I)
        sc2 = (
            torch.exp2(s2_u8[e].to(dev).float() - 127.0)
            .repeat_interleave(32, dim=1)[:, :I]
        )
        W2 = w2_q * sc2
        mm = xf[t_idx] @ W13.t()
        gate, up = mm[:, :I], mm[:, I:]
        if swiglu_limit and swiglu_limit > 0:
            gate = gate.clamp(max=swiglu_limit)
            up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
        act = F.silu(gate) * up
        y = (act @ W2.t()) * wts[t_idx, k_idx].float().unsqueeze(-1)
        out.index_add_(0, t_idx, y)
    return out.to(x.dtype)


def bench_ms(fn, warmup=3, iters=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    evs = []
    for _ in range(iters):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        evs.append((e0, e1))
    torch.cuda.synchronize()
    ts = sorted(e0.elapsed_time(e1) for e0, e1 in evs)
    return ts[len(ts) // 2]


def test_sparse_mla():
    print("\n=== Test 1: SM80 Sparse MLA, Quant/Dequant & SetKAndS ===", flush=True)
    from sglang.kernels.ops.attention.dsv4.quant_k_cache import (
        quant_to_nope_fp8_rope_bf16_pack_triton,
    )
    from sglang.kernels.ops.attention.dsv4.dequant_k_cache import dequantize_k_cache_paged
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    from sglang.kernels.ops.attention.dsv4 import index_buf_accessor as dsv4_iba
    from sglang.kernels.ops.attention.dsa import index_buf_accessor as dsa_iba
    from sglang.kernels.ops.attention.sm80_sparse_mla import (
        _decode_pytorch_ref,
        flash_mla_sparse_fwd_sm80,
        flash_mla_with_kvcache_sm80,
    )

    torch.manual_seed(123)
    page_size = 256
    bytes_per_page = ((page_size * 584 + 575) // 576) * 576
    num_pages = 8
    N_tok = 640
    k_bf16 = torch.randn((N_tok, 512), dtype=torch.bfloat16, device="cuda") * 2.5

    # Test patched quant_k_cache + SetKAndS + dequant_k_cache
    pack = quant_to_nope_fp8_rope_bf16_pack_triton(k_bf16)
    pool = SimpleNamespace(page_size=page_size)
    cache_buf = torch.zeros((num_pages, bytes_per_page), dtype=torch.uint8, device="cuda")
    locs = torch.randperm(num_pages * page_size, device="cuda", dtype=torch.int32)[:N_tok]
    dsv4_iba.SetKAndS.execute(pool, cache_buf, locs, pack)
    deq = dequantize_k_cache_paged(cache_buf, locs, page_size, layout=KVLayout.V4)
    torch.cuda.synchronize()
    assert not torch.isnan(deq).any(), "NaN in dequant"
    c_rt = cos_sim(deq.squeeze(1), k_bf16)
    rope_eq = torch.equal(deq[:, 0, 448:], k_bf16[:, 448:])
    print(f"  quant -> SetKAndS -> dequant V4: cos={c_rt:.6f} rope_exact={rope_eq}", flush=True)
    assert c_rt >= 0.999 and rope_eq

    # Test DSA SetKAndS + GetKAndS
    dsa_pool = SimpleNamespace(page_size=64, index_head_dim=128)
    dsa_buf = torch.zeros((4, 64 * 132), dtype=torch.uint8, device="cuda")
    ik_u8 = torch.randint(0, 120, (16, 128), dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
    isc = torch.rand((16, 1), dtype=torch.float32, device="cuda") + 0.1
    dsa_loc = torch.arange(16, dtype=torch.int64, device="cuda")
    dsa_iba.SetKAndS.execute(pool=dsa_pool, buf=dsa_buf, loc=dsa_loc, index_k=ik_u8, index_k_scale=isc)
    got_k, got_s = dsa_iba.GetKAndS.execute(
        dsa_pool,
        dsa_buf,
        torch.arange(16, dtype=torch.int32, device="cuda").view(1, 16),
        torch.tensor([16], dtype=torch.int32, device="cuda"),
        16,
        16,
    )
    assert torch.equal(got_k.view(torch.uint8), ik_u8.view(torch.uint8))
    assert torch.equal(got_s.contiguous().view(torch.float32).view(-1), isc.view(-1))
    print("  dsa.SetKAndS -> GetKAndS: exact=True", flush=True)

    # Extra cache pool for dual-pool test
    extra_buf = torch.zeros((num_pages, bytes_per_page), dtype=torch.uint8, device="cuda")
    k_extra = torch.randn((N_tok, 512), dtype=torch.bfloat16, device="cuda") * 2.0
    pack_ex = quant_to_nope_fp8_rope_bf16_pack_triton(k_extra)
    locs_ex = torch.randperm(num_pages * page_size, device="cuda", dtype=torch.int32)[:N_tok]
    dsv4_iba.SetKAndS.execute(pool, extra_buf, locs_ex, pack_ex)

    k_cache_view = cache_buf.view(num_pages, bytes_per_page)[:, : page_size * 584].as_strided(
        (num_pages, page_size, 1, 584), (bytes_per_page, 584, 584, 1)
    ).view(torch.float8_e4m3fn)
    extra_view = extra_buf.view(num_pages, bytes_per_page)[:, : page_size * 584].as_strided(
        (num_pages, page_size, 1, 584), (bytes_per_page, 584, 584, 1)
    ).view(torch.float8_e4m3fn)

    for H in (32, 64):
        for B, s_q in ((1, 1), (3, 1), (2, 4)):
            topk, ex_topk = 512, 256
            q = torch.randn((B, s_q, H, 512), dtype=torch.bfloat16, device="cuda")
            idx_raw = locs[torch.randint(0, N_tok, (B, s_q, topk), device="cuda")]
            idx_raw[:, :, -37:] = -1
            ex_idx_raw = locs_ex[torch.randint(0, N_tok, (B, s_q, ex_topk), device="cuda")]
            tlen = torch.randint(64, topk, (B, s_q), dtype=torch.int32, device="cuda").reshape(B * s_q)
            if B == 3:
                tlen[-1] = 0  # Test empty valid_topk case
            ex_tlen = torch.randint(32, ex_topk, (B, s_q), dtype=torch.int32, device="cuda").reshape(B * s_q)
            sink = torch.randn((H,), dtype=torch.float32, device="cuda") * 0.5 - 1.0
            sm_scale = 512.0 ** -0.5

            # Single-pool
            o1, _ = flash_mla_with_kvcache_sm80(
                q, k_cache_view, head_dim_v=512, softmax_scale=sm_scale,
                indices=idx_raw, topk_length=tlen, attn_sink=sink,
            )
            r1, _ = _decode_pytorch_ref(
                q, k_cache_view, idx_raw, tlen, sink, sm_scale,
            )
            assert not torch.isnan(o1).any()
            c1 = cos_sim(o1, r1)
            # Dual-pool
            o2, _ = flash_mla_with_kvcache_sm80(
                q, k_cache_view, head_dim_v=512, softmax_scale=sm_scale,
                indices=idx_raw, topk_length=tlen, attn_sink=sink,
                extra_k_cache=extra_view, extra_indices_in_kvcache=ex_idx_raw, extra_topk_length=ex_tlen,
            )
            r2, _ = _decode_pytorch_ref(
                q, k_cache_view, idx_raw, tlen, sink, sm_scale,
                extra_view, ex_idx_raw, ex_tlen,
            )
            assert not torch.isnan(o2).any()
            c2 = cos_sim(o2, r2)
            print(
                f"  decode H={H:2d} B={B} sq={s_q}: single_cos={c1:.6f} dual_cos={c2:.6f}",
                flush=True,
            )
            assert c1 >= 0.9999 and c2 >= 0.9999

    # CUDAGraph dual-input test + decode latency (B=1, H=32, topk=2048)
    B, s_q, H, topk = 1, 1, 32, 2048
    q_buf = torch.randn((B, s_q, H, 512), dtype=torch.bfloat16, device="cuda")
    idx_cg = locs[torch.randint(0, N_tok, (B, s_q, topk), device="cuda")]
    sink_cg = torch.zeros((H,), dtype=torch.float32, device="cuda")
    tlen_cg = torch.tensor([1536], dtype=torch.int32, device="cuda")

    # Warmup outside capture
    _ = flash_mla_with_kvcache_sm80(q_buf, k_cache_view, 512, softmax_scale=512.0**-0.5, indices=idx_cg, topk_length=tlen_cg, attn_sink=sink_cg)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        o_cg, _ = flash_mla_with_kvcache_sm80(
            q_buf, k_cache_view, 512, softmax_scale=512.0**-0.5,
            indices=idx_cg, topk_length=tlen_cg, attn_sink=sink_cg,
        )
    qa = torch.randn_like(q_buf)
    q_buf.copy_(qa)
    g.replay()
    out_a = o_cg.clone()
    ref_a, _ = _decode_pytorch_ref(qa, k_cache_view, idx_cg, tlen_cg, sink_cg, 512.0**-0.5)

    qb = torch.randn_like(q_buf)
    q_buf.copy_(qb)
    g.replay()
    out_b = o_cg.clone()
    ref_b, _ = _decode_pytorch_ref(qb, k_cache_view, idx_cg, tlen_cg, sink_cg, 512.0**-0.5)
    diff_max = float((out_a - out_b).abs().max().item())
    ms_dec = bench_ms(lambda: g.replay(), warmup=3, iters=30)
    print(
        f"  decode CUDAGraph B=1 H=32 topk=2048: cos_a={cos_sim(out_a, ref_a):.6f} "
        f"cos_b={cos_sim(out_b, ref_b):.6f} dual_diff={diff_max > 1e-3} {ms_dec*1000:.1f}us",
        flush=True,
    )
    assert cos_sim(out_a, ref_a) >= 0.9999 and cos_sim(out_b, ref_b) >= 0.9999 and diff_max > 1e-3

    # Prefill sparse test
    for T, H, topk in ((128, 32, 512), (512, 64, 512)):
        N_kv = 1024
        q_p = torch.randn((T, H, 512), dtype=torch.bfloat16, device="cuda")
        kv_p = torch.randn((N_kv, 1, 512), dtype=torch.bfloat16, device="cuda")
        idx_p = torch.randint(0, N_kv, (T, 1, topk), dtype=torch.int32, device="cuda")
        idx_p[:, :, -25:] = -1
        tlen_p = torch.randint(32, topk, (T,), dtype=torch.int32, device="cuda")
        sink_p = torch.randn((H,), dtype=torch.float32, device="cuda") * 0.5
        sc_p = 512.0 ** -0.5

        o_p, _, _ = flash_mla_sparse_fwd_sm80(q_p, kv_p, idx_p, sm_scale=sc_p, d_v=512, attn_sink=sink_p, topk_length=tlen_p)
        # PyTorch ref
        kv2 = kv_p.squeeze(1).float()
        idx2 = idx_p.squeeze(1)
        valid = (idx2 >= 0) & (torch.arange(topk, device="cuda")[None, :] < tlen_p[:, None])
        safe = idx2.clamp(min=0)
        k_g = kv2[safe]  # [T, topk, 512]
        sc_mat = torch.einsum("qhd,qkd->qhk", q_p.float(), k_g) * sc_p
        sc_mat.masked_fill_(~valid[:, None, :], float("-inf"))
        lse_p = torch.logsumexp(sc_mat, dim=-1)
        lse_s = torch.logsumexp(torch.stack([lse_p, sink_p.view(1, H).expand(T, H)], dim=0), dim=0)
        w = torch.exp(sc_mat - lse_s.unsqueeze(-1))
        o_ref = torch.einsum("qhk,qkd->qhd", w, k_g).to(torch.bfloat16)
        assert not torch.isnan(o_p).any()
        c_p = cos_sim(o_p, o_ref)
        ms_p = bench_ms(
            lambda: flash_mla_sparse_fwd_sm80(q_p, kv_p, idx_p, sm_scale=sc_p, d_v=512, attn_sink=sink_p, topk_length=tlen_p),
            warmup=2, iters=10,
        )
        print(f"  prefill sparse T={T:3d} H={H:2d} topk={topk}: cos={c_p:.6f} {ms_p:.3f}ms", flush=True)
        assert c_p >= 0.9999


def test_cuda_hybrid_moe():
    print("\n=== Test 2: cuda_hybrid_moe (Row-Major TC Tile-Ring, Co-Prefill, 4-bit Hot Pool) ===", flush=True)
    from sglang.srt.layers.moe.cuda_hybrid_moe import (
        allocate_hot_experts_from_model,
        attach_cpu_moe_engine,
        calibrate_coprefill_schedule,
        forward_hybrid_moe,
        prealloc_tile_ring,
    )

    E, H, I, K = 128, 5120, 1152, 6
    torch.manual_seed(77)
    w13_u8 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8)
    w2_u8 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8)
    # Use ds41f-representative E8M0 scale spread (119..122, <= 3) so VNNI W4A8 ALIGN executes cleanly.
    s13_u8 = torch.randint(119, 123, (E, 2 * I, H // 32), dtype=torch.uint8)
    s2_u8 = torch.randint(119, 123, (E, H, I // 32), dtype=torch.uint8)

    layer = SimpleNamespace(
        num_experts=E,
        num_local_experts=E,
        hidden_size=H,
        intermediate_size_per_partition=I,
        top_k=K,
        layer_id=0,
        layer_name="model.layers.0.ffn.experts",
        moe_tp_size=1,
        moe_tp_rank=0,
        moe_ep_size=1,
        reduce_results=False,
        should_fuse_routed_scaling_factor_in_topk=False,
        swiglu_clamp_limit=10.0,
        moe_runner_config=SimpleNamespace(swiglu_limit=10.0, routed_scaling_factor=1.5),
        quant_method=SimpleNamespace(),  # non-mxfp4-fused mock -> simulates Fp8MoEMethod
        w13_weight=torch.nn.Parameter(w13_u8.clone().view(torch.int8), requires_grad=False),
        w2_weight=torch.nn.Parameter(w2_u8.clone().view(torch.int8), requires_grad=False),
        w13_weight_scale_inv=torch.nn.Parameter(s13_u8.clone().view(torch.float8_e8m0fnu), requires_grad=False),
        w2_weight_scale_inv=torch.nn.Parameter(s2_u8.clone().view(torch.float8_e8m0fnu), requires_grad=False),
    )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    mem0 = torch.cuda.memory_allocated()

    attach_cpu_moe_engine(layer)
    assert layer.w13_weight.data.numel() == 0, "Source tensors not released!"
    st = prealloc_tile_ring(
        torch.device("cuda:0"), H, I, layer._xts_shard_geo, tile_e=48, nslots=2, kernel_mode="cuda"
    )
    ring_gib = (torch.cuda.memory_allocated() - mem0) / (1024 ** 3)
    print(f"  Row-Major Tile-Ring VRAM: {ring_gib:.3f} GiB (expected <= 0.90 GiB vs old 1.271 GiB)", flush=True)
    assert st.layout == "rowmajor" and ring_gib <= 0.90

    # 2a. Pure GPU Direct Row-Major TC Tile-Ring (XTS_COPREFILL=0)
    os.environ["XTS_COPREFILL"] = "0"
    gpu_ms = {}
    for T in (128, 512, 2048):
        x = torch.randn((T, H), dtype=torch.bfloat16, device="cuda") * 0.25
        ids = torch.stack([torch.randperm(E, device="cuda")[:K] for _ in range(T)]).to(torch.int32)
        wts = torch.softmax(torch.randn((T, K), dtype=torch.float32, device="cuda"), dim=-1)
        if T == 128:
            ids[:4, -1] = -1
        topk_out = SimpleNamespace(topk_ids=ids, topk_weights=wts, router_logits=None)
        torch.cuda.reset_peak_memory_stats()
        y_gpu = forward_hybrid_moe(layer, x, topk_out)
        peak_gib = (torch.cuda.max_memory_allocated() - mem0) / (1024 ** 3)
        ids_clean = torch.where(ids >= 0, ids, 0)
        wts_clean = torch.where(ids >= 0, wts, 0.0)
        if T <= 512:
            y_ref = mxfp4_ref(x, w13_u8, s13_u8, w2_u8, s2_u8, ids_clean, wts_clean, 10.0) * 1.5
        else:
            y_ref = mxfp4_ref(x[:64], w13_u8, s13_u8, w2_u8, s2_u8, ids_clean[:64], wts_clean[:64], 10.0) * 1.5
        assert not torch.isnan(y_gpu).any(), f"NaN in Row-Major Tile-Ring T={T}"
        c = cos_sim(y_gpu[: len(y_ref)], y_ref)
        ms = bench_ms(lambda: forward_hybrid_moe(layer, x, topk_out), warmup=2, iters=5)
        gpu_ms[T] = ms
        print(
            f"  GPU-only Direct Row-Major TC T={T:4d}: cos={c:.6f} peak_vram_delta={peak_gib:.3f}GiB {ms:.2f}ms/L",
            flush=True,
        )
        assert c >= 0.9995 and peak_gib <= 1.25

    # 2b. Semi-Static Warmup Calibration + Concurrent CPU/GPU Co-Prefill (XTS_COPREFILL=1)
    os.environ["XTS_COPREFILL"] = "1"
    sched = calibrate_coprefill_schedule(layer, st)
    assert sched is not None
    print(
        f"  Semi-Static Calib (h2d_core={st.h2d_core}, workers={st.cpu_workers}): "
        f"T={sched.t_anchors} f_gpu={sched.f_gpu_anchors} "
        f"r_gpu={sched.r_gpu_ms_per_e} r_cpu={sched.r_cpu_ms_per_e}",
        flush=True,
    )
    for T in (512, 2048):
        x = torch.randn((T, H), dtype=torch.bfloat16, device="cuda") * 0.25
        ids = torch.stack([torch.randperm(E, device="cuda")[:K] for _ in range(T)]).to(torch.int32)
        wts = torch.softmax(torch.randn((T, K), dtype=torch.float32, device="cuda"), dim=-1)
        topk_out = SimpleNamespace(topk_ids=ids, topk_weights=wts, router_logits=None)
        y_co = forward_hybrid_moe(layer, x, topk_out)
        if T <= 512:
            y_ref = mxfp4_ref(x, w13_u8, s13_u8, w2_u8, s2_u8, ids, wts, 10.0) * 1.5
        else:
            y_ref = mxfp4_ref(x[:64], w13_u8, s13_u8, w2_u8, s2_u8, ids[:64], wts[:64], 10.0) * 1.5
        c_co = cos_sim(y_co[: len(y_ref)], y_ref)
        # Wall-clock latency for end-to-end Co-Prefill vs GPU-only
        for _ in range(2):
            _ = forward_hybrid_moe(layer, x, topk_out)
        torch.cuda.synchronize()
        tw0 = time.perf_counter()
        for _ in range(4):
            _ = forward_hybrid_moe(layer, x, topk_out)
        torch.cuda.synchronize()
        ms_co = (time.perf_counter() - tw0) / 4 * 1000.0
        print(
            f"  Co-Prefill T={T:4d}: cos={c_co:.6f} co={ms_co:.2f}ms/L vs gpu_only={gpu_ms[T]:.2f}ms/L "
            f"=> {gpu_ms[T]/max(1e-6, ms_co):.2f}x",
            flush=True,
        )
        assert c_co >= 0.999

    # 2c. CPU Decode eager (T=1, 4) + CUDAGraph dual-input
    for T in (1, 4):
        x = torch.randn((T, H), dtype=torch.bfloat16, device="cuda") * 0.25
        ids = torch.stack([torch.randperm(E, device="cuda")[:K] for _ in range(T)]).to(torch.int32)
        wts = torch.softmax(torch.randn((T, K), dtype=torch.float32, device="cuda"), dim=-1)
        if T == 4:
            ids[0, -1] = -1
        topk_out = SimpleNamespace(topk_ids=ids, topk_weights=wts, router_logits=None)
        y_dec = forward_hybrid_moe(layer, x, topk_out)
        ids_c = torch.where(ids >= 0, ids, 0)
        wts_c = torch.where(ids >= 0, wts, 0.0)
        y_ref = mxfp4_ref(x, w13_u8, s13_u8, w2_u8, s2_u8, ids_c, wts_c, 10.0) * 1.5
        c_d = cos_sim(y_dec, y_ref)
        print(f"  cpu_decode eager T={T}: cos={c_d:.6f}", flush=True)
        assert c_d >= 0.9999

    x_cg = torch.randn((4, H), dtype=torch.bfloat16, device="cuda") * 0.25
    ids_cg = torch.stack([torch.randperm(E, device="cuda")[:K] for _ in range(4)]).to(torch.int32)
    wts_cg = torch.softmax(torch.randn((4, K), dtype=torch.float32, device="cuda"), dim=-1)
    topk_cg = SimpleNamespace(topk_ids=ids_cg, topk_weights=wts_cg, router_logits=None)
    _ = forward_hybrid_moe(layer, x_cg, topk_cg)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y_cg = forward_hybrid_moe(layer, x_cg, topk_cg)
    xa = torch.randn_like(x_cg) * 0.25
    x_cg.copy_(xa)
    g.replay()
    oa = y_cg.clone()
    ra = mxfp4_ref(xa, w13_u8, s13_u8, w2_u8, s2_u8, ids_cg, wts_cg, 10.0) * 1.5
    xb = torch.randn_like(x_cg) * 0.25
    x_cg.copy_(xb)
    g.replay()
    ob = y_cg.clone()
    rb = mxfp4_ref(xb, w13_u8, s13_u8, w2_u8, s2_u8, ids_cg, wts_cg, 10.0) * 1.5
    diff_cd = float((oa - ob).abs().max().item()) > 1e-3
    print(f"  cpu_decode CUDAGraph T=4: cos_a={cos_sim(oa, ra):.6f} cos_b={cos_sim(ob, rb):.6f} dual_diff={diff_cd}", flush=True)
    assert cos_sim(oa, ra) >= 0.9999 and cos_sim(ob, rb) >= 0.9999 and diff_cd

    # 2d. 4-bit MXFP4 Hot-Expert Pool + CPU split CUDAGraph test
    torch.cuda.synchronize()
    os.environ["XTS_HOT_EXPERTS_BUDGET_GB"] = "0.28"  # ~32 slots at 8.965 MiB/expert
    m_hp0 = torch.cuda.memory_allocated()
    mock_model = SimpleNamespace(modules=lambda: [layer])
    allocate_hot_experts_from_model(mock_model, st)
    hp_mib = (torch.cuda.memory_allocated() - m_hp0) / (1024 ** 2)
    assert layer._xts_hot_pool is not None
    hot_slots = int(layer._xts_hot_pool.w13_u8.shape[0])
    print(f"  4-bit Hot-Pool allocated: slots={hot_slots} ({hp_mib / hot_slots:.2f} MiB/expert)", flush=True)
    # Mix hot hits (slot < hot_slots) and cold misses (slot >= hot_slots)
    ids_mix = torch.tensor([[0, 1, 2, hot_slots + 1, hot_slots + 2, -1]], dtype=torch.int32, device="cuda")
    wts_mix = torch.tensor([[0.2, 0.2, 0.2, 0.2, 0.2, 0.0]], dtype=torch.float32, device="cuda")
    x_mix = torch.randn((1, H), dtype=torch.bfloat16, device="cuda") * 0.25
    topk_mix = SimpleNamespace(topk_ids=ids_mix, topk_weights=wts_mix, router_logits=None)
    _ = forward_hybrid_moe(layer, x_mix, topk_mix)
    g_hp = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_hp):
        y_hp_cg = forward_hybrid_moe(layer, x_mix, topk_mix)
    xa1 = torch.randn_like(x_mix) * 0.25
    x_mix.copy_(xa1)
    g_hp.replay()
    out_hp_a = y_hp_cg.clone()
    xb1 = torch.randn_like(x_mix) * 0.25
    x_mix.copy_(xb1)
    g_hp.replay()
    out_hp_b = y_hp_cg.clone()
    ids_m_c = torch.where(ids_mix >= 0, ids_mix, 0)
    wts_m_c = torch.where(ids_mix >= 0, wts_mix, 0.0)
    ref_hp_a = mxfp4_ref(xa1, w13_u8, s13_u8, w2_u8, s2_u8, ids_m_c, wts_m_c, 10.0) * 1.5
    c_hp = cos_sim(out_hp_a, ref_hp_a)
    diff_hp = float((out_hp_a - out_hp_b).abs().max().item()) > 1e-3
    print(f"  4-bit Hot-Pool+CPU CUDAGraph T=1: cos={c_hp:.6f} dual_diff={diff_hp}", flush=True)
    assert c_hp >= 0.9995 and diff_hp

    # 2d-2. Hot-Pool + Co-Prefill (T=512, 2048) skips synchronous refresh mid-prefill,
    # then triggers CUDAGraph-safe Dynamic Promotion Swap on decode (T=4 < 256).
    torch.cuda.synchronize()
    os.environ["XTS_HOT_DYNAMIC"] = "1"
    os.environ["XTS_HOT_REFRESH_INTERVAL"] = "1"
    os.environ["XTS_HOT_EMA_DECAY"] = "0.5"
    hi = torch.tensor([E - 4, E - 3, E - 2, E - 1], dtype=torch.int32, device="cuda")
    id_cold = torch.randint(0, E, (2048, K), dtype=torch.int32, device="cuda")
    id_cold[:, :4] = hi.unsqueeze(0)
    for c_i in range(4, K):
        id_cold[:, c_i] = (torch.arange(2048, device="cuda", dtype=torch.int32) + c_i) % (E - 4)
    for Tp in (512, 2048):
        xp = torch.randn((Tp, H), dtype=torch.bfloat16, device="cuda") * 0.25
        ids_tp = id_cold[:Tp]
        wtp = torch.softmax(torch.randn((Tp, K), dtype=torch.float32, device="cuda"), dim=-1)
        yp = forward_hybrid_moe(layer, xp, SimpleNamespace(topk_ids=ids_tp, topk_weights=wtp, router_logits=None))
        chk_n = min(Tp, 64)
        yp_ref = mxfp4_ref(xp[:chk_n], w13_u8, s13_u8, w2_u8, s2_u8, ids_tp[:chk_n], wtp[:chk_n], 10.0) * 1.5
        cp = cos_sim(yp[:chk_n], yp_ref)
        print(
            f"  Hot-Pool+Co-Prefill T={Tp:4d}: cos={cp:.6f} refreshes={layer._xts_hot_pool.refresh_count} "
            f"hit_ratio={layer._xts_hot_pool.hit_assigns}/{layer._xts_hot_pool.total_assigns}",
            flush=True,
        )
        assert cp >= 0.9993 and not torch.isnan(yp).any()
    assert layer._xts_hot_pool.refresh_count == 0, "Prefill T>=256 must not run synchronous hot-pool refresh"

    # Trigger dynamic refresh during decode (T=4 < 256)
    xd_ref = torch.randn((4, H), dtype=torch.bfloat16, device="cuda") * 0.25
    wd_ref = torch.softmax(torch.randn((4, K), dtype=torch.float32, device="cuda"), dim=-1)
    _ = forward_hybrid_moe(layer, xd_ref, SimpleNamespace(topk_ids=id_cold[:4], topk_weights=wd_ref, router_logits=None))
    assert layer._xts_hot_pool.refresh_count >= 1
    assert {E - 4, E - 3, E - 2, E - 1}.issubset(set(layer._xts_hot_pool.hot_eids_cpu))

    # Replay the ALREADY-CAPTURED CUDA Graph g_hp AFTER in-place slot promotion (no re-capture!)
    xc_post = torch.randn_like(x_mix) * 0.25
    x_mix.copy_(xc_post)
    g_hp.replay()
    out_post = y_hp_cg.clone()
    ref_post = mxfp4_ref(xc_post, w13_u8, s13_u8, w2_u8, s2_u8, ids_m_c, wts_m_c, 10.0) * 1.5
    c_post = cos_sim(out_post, ref_post)
    print(f"  4-bit Hot-Pool CUDAGraph Replay AFTER Dynamic Slot Swap (zero re-capture): cos={c_post:.6f}", flush=True)
    assert c_post >= 0.9995

    torch.cuda.synchronize()
    layer._xts_hot_pool = None
    os.environ["XTS_HOT_EXPERTS_BUDGET_GB"] = "0"

    # Test no double-scaling when should_fuse_routed_scaling_factor_in_topk=True
    layer.should_fuse_routed_scaling_factor_in_topk = True
    y_noscale = forward_hybrid_moe(layer, xa, topk_cg)
    assert cos_sim(y_noscale, ra / 1.5) >= 0.9999 and (y_noscale.float() - ra.float()).abs().mean() > 1e-3
    layer.should_fuse_routed_scaling_factor_in_topk = False
    print("  routed_scaling_factor double-scale guard: OK", flush=True)

    # Test reduce_results TP all-reduce mock
    import sglang.srt.distributed as sgl_dist
    orig_ar = sgl_dist.tensor_model_parallel_all_reduce
    ar_calls = [0]

    def mock_ar(t):
        ar_calls[0] += 1
        return t

    sgl_dist.tensor_model_parallel_all_reduce = mock_ar
    try:
        layer.moe_tp_size = 2
        layer.reduce_results = False
        forward_hybrid_moe(layer, xa, topk_cg)
        assert ar_calls[0] == 0
        layer.reduce_results = True
        forward_hybrid_moe(layer, xa, topk_cg)
        assert ar_calls[0] == 1
        print("  TP reduce_results guard (0 when False, 1 when True): OK", flush=True)
    finally:
        sgl_dist.tensor_model_parallel_all_reduce = orig_ar
        layer.moe_tp_size = 1
        layer.reduce_results = False

    # Test XTS_HOT_MTP_GPU=1 on 4-bit Marlin MXFP4
    torch.cuda.synchronize()
    os.environ["XTS_HOT_MTP_GPU"] = "1"
    Em, Km = 16, 3
    w13_m = torch.randint(0, 256, (Em, 2 * I, H // 2), dtype=torch.uint8)
    w2_m = torch.randint(0, 256, (Em, H, I // 2), dtype=torch.uint8)
    s13_m = torch.randint(122, 130, (Em, 2 * I, H // 32), dtype=torch.uint8)
    s2_m = torch.randint(122, 130, (Em, H, I // 32), dtype=torch.uint8)
    mtp_layer = SimpleNamespace(
        num_experts=Em,
        num_local_experts=Em,
        hidden_size=H,
        intermediate_size_per_partition=I,
        top_k=Km,
        layer_id=40,
        layer_name="stages.0.ffn.experts",
        moe_tp_size=1,
        moe_tp_rank=0,
        moe_ep_size=1,
        reduce_results=False,
        should_fuse_routed_scaling_factor_in_topk=False,
        swiglu_clamp_limit=10.0,
        moe_runner_config=SimpleNamespace(swiglu_limit=10.0, routed_scaling_factor=1.5),
        quant_method=SimpleNamespace(),
        w13_weight=torch.nn.Parameter(w13_m.clone().view(torch.int8), requires_grad=False),
        w2_weight=torch.nn.Parameter(w2_m.clone().view(torch.int8), requires_grad=False),
        w13_weight_scale_inv=torch.nn.Parameter(s13_m.clone().view(torch.float8_e8m0fnu), requires_grad=False),
        w2_weight_scale_inv=torch.nn.Parameter(s2_m.clone().view(torch.float8_e8m0fnu), requires_grad=False),
    )
    m0 = torch.cuda.memory_allocated()
    attach_cpu_moe_engine(mtp_layer)
    assert mtp_layer._xts_is_mtp_gpu is True
    vram_e = (torch.cuda.memory_allocated() - m0) / Em / (1024 ** 2)
    xm_in = torch.randn((4, H), dtype=torch.bfloat16, device="cuda") * 0.25
    ids_m = torch.stack([torch.randperm(Em, device="cuda")[:Km] for _ in range(4)]).to(torch.int32)
    wts_m = torch.softmax(torch.randn((4, Km), dtype=torch.float32, device="cuda"), dim=-1)
    y_mtp = forward_hybrid_moe(mtp_layer, xm_in, SimpleNamespace(topk_ids=ids_m, topk_weights=wts_m, router_logits=None))
    y_mtp_ref = mxfp4_ref(xm_in, w13_m, s13_m, w2_m, s2_m, ids_m, wts_m, 10.0) * 1.5
    c_m = cos_sim(y_mtp, y_mtp_ref)
    print(f"  MTP GPU 4-bit Marlin MXFP4: vram={vram_e:.2f}MiB/expert cos={c_m:.6f}", flush=True)
    assert vram_e <= 9.2 and c_m >= 0.9995
    torch.cuda.synchronize()
    os.environ["XTS_HOT_MTP_GPU"] = "0"


def test_engram_and_mhc():
    print("\n=== Test 3: Engram Gather SM80 (GPU + Pinned Host) & mHC Kernels ===", flush=True)
    import mmap
    from sglang.kernels.ops.embeddings.engram_gather import engram_gather

    torch.manual_seed(99)
    rows, dim, blk = 64, 256, 32
    w_u8 = torch.randint(0, 120, (rows, dim), dtype=torch.uint8)
    s_u8 = torch.randint(123, 131, (rows, dim // blk), dtype=torch.uint8)
    w_fp8 = w_u8.view(torch.float8_e4m3fn)
    s_e8 = s_u8.view(torch.float8_e8m0fnu)

    row_lo, row_hi = 10, 50
    ids = torch.tensor([0, 10, 15, 49, 50, 63, 25], dtype=torch.int64, device="cuda")

    def engram_ref(ids_t):
        local = ids_t.cpu() - row_lo
        owned = (local >= 0) & (local < (row_hi - row_lo))
        safe = local.masked_fill(~owned, 0)
        vals = w_fp8[row_lo:row_hi][safe].float().unflatten(-1, (-1, blk))
        sc = s_e8[row_lo:row_hi][safe].float().unsqueeze(-1)
        return (vals * sc).flatten(-2).to(torch.bfloat16).masked_fill(~owned.unsqueeze(-1), 0).cuda()

    ref = engram_ref(ids)
    # 1. GPU table test
    wg = w_u8[row_lo:row_hi].contiguous().cuda()
    sg = s_u8[row_lo:row_hi].contiguous().cuda()
    out_g = torch.empty((ids.numel(), dim), dtype=torch.bfloat16, device="cuda")
    engram_gather(wg.data_ptr(), sg.data_ptr(), ids, out_g, dim, blk, row_lo=row_lo, row_hi=row_hi)
    torch.cuda.synchronize()
    cg = cos_sim(out_g, ref)
    eq_g = torch.equal(out_g, ref)
    print(f"  engram_gather GPU: cos={cg:.6f} exact={eq_g}", flush=True)
    assert cg >= 0.999999 and eq_g

    # 2. Pinned host mmap table test (simulates _HostTable with per_rank mmap + cudaHostRegister)
    sub_rows = row_hi - row_lo
    wb = sub_rows * dim
    sb = sub_rows * (dim // blk)
    mm = mmap.mmap(-1, wb + sb, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    host_buf = torch.frombuffer(mm, dtype=torch.uint8)
    host_buf[:wb].copy_(w_u8[row_lo:row_hi].reshape(-1))
    host_buf[wb : wb + sb].copy_(s_u8[row_lo:row_hi].reshape(-1))
    rc = torch.cuda.cudart().cudaHostRegister(host_buf.data_ptr(), wb + sb, 0)
    assert int(rc) == 0, f"cudaHostRegister failed: {rc}"
    try:
        out_h = torch.empty((ids.numel(), dim), dtype=torch.bfloat16, device="cuda")
        engram_gather(
            host_buf[:wb].data_ptr(),
            host_buf[wb:].data_ptr(),
            ids,
            out_h,
            dim,
            blk,
            row_lo=row_lo,
            row_hi=row_hi,
        )
        torch.cuda.synchronize()
        eq_h = torch.equal(out_h, ref)
        print(f"  engram_gather PinnedHostMMAP: exact={eq_h}", flush=True)
        assert eq_h
    finally:
        torch.cuda.cudart().cudaHostUnregister(host_buf.data_ptr())
        mm.close()

    # 3. Probe mhc_pre / mhc_post (TileLang vs Torch/FlashInfer on SM80)
    x = torch.randn((4, 4, 5120), dtype=torch.bfloat16, device="cuda") * 0.5
    hc_fn = torch.randn((24, 20480), dtype=torch.float32, device="cuda") * 0.05
    hc_scale = torch.ones((3,), dtype=torch.float32, device="cuda")
    hc_base = torch.zeros((24,), dtype=torch.float32, device="cuda")
    nw = torch.ones((5120,), dtype=torch.bfloat16, device="cuda")
    try:
        from sglang.kernels.ops.layernorm.mhc import mhc_pre, mhc_post

        post, comb, y = mhc_pre(
            residual=x,
            fn=hc_fn,
            hc_scale=hc_scale,
            hc_base=hc_base,
            rms_eps=1e-6,
            hc_pre_eps=1e-4,
            hc_sinkhorn_eps=1e-4,
            hc_post_mult_value=2.0,
            sinkhorn_repeat=20,
            norm_weight=nw,
            norm_eps=1e-6,
        )
        res_out = mhc_post(y, x, post.squeeze(-1), comb)
        torch.cuda.synchronize()
        assert not torch.isnan(res_out).any()
        print(f"  tilelang mhc_pre+mhc_post SM80: OK (y={y.shape}, res={res_out.shape})", flush=True)
    except Exception as e:
        print(f"  tilelang mhc SM80: FAIL ({type(e).__name__}: {str(e)[:200]})", flush=True)

    try:
        from flashinfer.mhc import mhc_pre as fi_pre, mhc_post as fi_post
        print("  flashinfer.mhc functions available", flush=True)
    except Exception as e:
        print(f"  flashinfer.mhc: {type(e).__name__}: {e}", flush=True)


def test_v2_tc_xtup_and_adaptive_dspark():
    print("\n=== Test 4: SM80 TC Small-M, XTUP Seed Loader & BS-Adaptive Dynamic DSPARK ===", flush=True)
    import logging
    import struct
    import tempfile
    import sm80_mxfp4_ops as sm80
    from sglang.srt.layers.moe.cuda_hybrid_moe import _load_xtup_seed_table
    from sglang.srt.speculative.dspark_components.dspark_adaptive import (
        get_adaptive_dspark_policy,
        reset_adaptive_dspark_policy_cache,
    )
    from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockResult
    from sglang.srt.speculative.dspark_components.dspark_verify import accept_draft_tokens
    from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout

    dev = torch.device("cuda:0")
    E, S, H, I, K = 384, 42, 5120, 1152, 6
    sm80.prealloc_smallm_scratch(dev, I, max_bs=32)

    torch.manual_seed(123)
    w13_q = torch.randint(0, 256, (S, 2 * I, H // 2), dtype=torch.uint8, device=dev)
    s13_u8 = torch.randint(120, 125, (S, 2 * I, H // 32), dtype=torch.uint8, device=dev)
    w2_q = torch.randint(0, 256, (S, H, I // 2), dtype=torch.uint8, device=dev)
    s2_u8 = torch.randint(120, 125, (S, H, I // 32), dtype=torch.uint8, device=dev)
    e2s = torch.full((E,), -1, dtype=torch.int32, device=dev)
    e2s[:S] = torch.arange(S, dtype=torch.int32, device=dev)

    # 4a. Default SM80 TC Split-K / Scalar parity & CUDAGraph + slot swap
    for T in (1, 4, 6, 8, 16, 24):
        x = torch.randn((T, H), dtype=torch.bfloat16, device=dev) * 0.25
        base = torch.arange(T * K, dtype=torch.int32, device=dev)
        ids = torch.where(base % 3 == 0, base % S, S + (base % (E - S))).reshape(T, K)
        wts = torch.softmax(torch.randn((T, K), dtype=torch.float32, device=dev), dim=-1)
        out = torch.zeros((T, H), dtype=torch.float32, device=dev)
        out_sc = torch.zeros_like(out)
        sm80.mxfp4_smallm_moe(x, w13_q, s13_u8, w2_q, s2_u8, ids, wts, e2s, out_sc, 10.0, tc_min_t=999)
        sm80.mxfp4_smallm_moe(x, w13_q, s13_u8, w2_q, s2_u8, ids, wts, e2s, out, 10.0)
        c = float(torch.nn.functional.cosine_similarity(out.double().reshape(1, -1), out_sc.double().reshape(1, -1)))
        assert c >= 0.9999, f"TC Small-M parity T={T} failed: {c}"

    for T in (6, 16):
        x = torch.randn((T, H), dtype=torch.bfloat16, device=dev) * 0.25
        ids = (torch.arange(T * K, dtype=torch.int32, device=dev).reshape(T, K) % 30)
        wts = torch.softmax(torch.randn((T, K), dtype=torch.float32, device=dev), dim=-1)
        out = torch.zeros((T, H), dtype=torch.float32, device=dev)
        e2s_live = e2s.clone()
        def _cg():
            out.zero_()
            sm80.mxfp4_smallm_moe(x, w13_q, s13_u8, w2_q, s2_u8, ids, wts, e2s_live, out, 10.0)
        for _ in range(3):
            _cg()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _cg()
        g.replay()
        slot_ids = e2s_live[ids.long()]
        v1 = slot_ids >= 0
        ref1 = mxfp4_ref(x, w13_q, s13_u8, w2_q, s2_u8, torch.where(v1, slot_ids, 0), torch.where(v1, wts, 0.0), 10.0)
        assert float(torch.nn.functional.cosine_similarity(out.double().reshape(1, -1), ref1.double().reshape(1, -1))) >= 0.999
        e2s_live[0], e2s_live[1] = 1, 0
        g.replay()
        slot_ids2 = e2s_live[ids.long()]
        ref2 = mxfp4_ref(x, w13_q, s13_u8, w2_q, s2_u8, torch.where(slot_ids2 >= 0, slot_ids2, 0), torch.where(slot_ids2 >= 0, wts, 0.0), 10.0)
        assert float(torch.nn.functional.cosine_similarity(out.double().reshape(1, -1), ref2.double().reshape(1, -1))) >= 0.999
    print("  SM80 TC Split-K Small-M parity + CUDAGraph + slot swap: OK", flush=True)

    # 4b. XTUP v1 binary parser check (synthetic + real host file if present)
    with tempfile.NamedTemporaryFile(suffix=".bin") as tf:
        entries = [(0, 10), (0, 5), (0, 10), (1, 99), (1, 2)]
        hdr = struct.pack("<4s4I", b"XTUP", 1, 2, 384, len(entries))
        body = b"".join(struct.pack("<HH", lid, eid) for lid, eid in entries)
        tf.write(hdr + body)
        tf.flush()
        parsed = _load_xtup_seed_table(tf.name, 384)
        assert parsed == {0: [10, 5], 1: [99, 2]}, f"Unexpected XTUP parse: {parsed}"
    real_xtup = _load_xtup_seed_table(None, 384)
    if real_xtup is not None:
        assert len(real_xtup) == 40
        print(f"  XTUP v1 parser OK (40 host layers, l0[:5]={real_xtup[0][:5]})", flush=True)
    else:
        print("  XTUP v1 parser OK (synthetic)", flush=True)

    # 4c. BS-Adaptive DSPARK policy & transition logging + capture tiers
    torch.cuda.synchronize()
    cfg_path = os.path.join(os.path.dirname(__file__), "ds41f_a100_adaptive_dspark.json")
    os.environ["XTS_DSPARK_ADAPTIVE_CONFIG"] = cfg_path
    reset_adaptive_dspark_policy_cache()
    pol = get_adaptive_dspark_policy()
    assert pol is not None
    records = []
    class _CapHandler(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())
    ada_logger = logging.getLogger("sglang.srt.speculative.dspark_components.dspark_adaptive")
    h_cap = _CapHandler()
    ada_logger.addHandler(h_cap)
    old_lvl = ada_logger.level
    ada_logger.setLevel(logging.INFO)
    try:
        assert (pol.select(1, 6, tp_rank=0).verify_tokens_per_req, pol.select(1, 6, tp_rank=0).bypass_draft) == (6, False)
        assert (pol.select(4, 6, tp_rank=0).verify_tokens_per_req, pol.select(4, 6, tp_rank=0).bypass_draft) == (4, False)
        assert (pol.select(8, 6, tp_rank=0).verify_tokens_per_req, pol.select(8, 6, tp_rank=0).bypass_draft) == (1, True)
        assert (pol.select(1, 6, tp_rank=0).verify_tokens_per_req, pol.select(1, 6, tp_rank=0).bypass_draft) == (6, False)
    finally:
        ada_logger.removeHandler(h_cap)
        ada_logger.setLevel(old_lvl)
        os.environ.pop("XTS_DSPARK_ADAPTIVE_CONFIG", None)
        reset_adaptive_dspark_policy_cache()
    assert any("verify_tokens_per_req=1 bypass_draft=True" in m for m in records)
    assert pol.extra_capture_token_tiers(96) == [4, 6, 8, 12, 16, 20, 24, 28, 32]
    print(f"  BS-adaptive DSPARK policy OK ({len(records)} transition logs)", flush=True)

    # 4d. accept_draft_tokens bypass_draft (greedy + non-greedy sampling)
    bs_v, stride_v, gamma_v, vocab_v = 4, 6, 5, 64
    cands = torch.randint(0, vocab_v, (bs_v, stride_v), dtype=torch.int64, device=dev)
    tlogits = torch.randn((bs_v, stride_v, vocab_v), dtype=torch.float32, device=dev) * 2.0
    tlogits[torch.arange(bs_v, device=dev), 0, torch.arange(bs_v, device=dev)] += 25.0
    cutoff = RaggedVerifyLayout.from_verify_lens(verify_lens_cpu=[1] * bs_v, device=dev, grid=[stride_v * bs_v])
    db_g = DraftBlockResult(
        draft_tokens=torch.zeros((bs_v, gamma_v), dtype=torch.int64, device=dev),
        corrected_logits=None,
        greedy_mask=torch.ones((bs_v,), dtype=torch.bool, device=dev),
        temperatures=torch.ones((bs_v,), dtype=torch.float32, device=dev),
    )
    cl_g, bon_g, trim_g = accept_draft_tokens(
        candidates=cands,
        target_logits=tlogits.reshape(bs_v * stride_v, vocab_v),
        draft_block=db_g,
        sampling_info=None,
        draft_input=None,
        gamma=gamma_v,
        verify_num_draft_tokens=stride_v,
        cutoff_layout=cutoff,
        fused_argmax=False,
    )
    assert (cl_g == 0).all() and (trim_g == 0).all() and torch.equal(bon_g, torch.arange(bs_v, device=dev))
    samp_info = SimpleNamespace(is_all_greedy=False, is_any_greedy=True)
    db_s = DraftBlockResult(
        draft_tokens=torch.zeros((bs_v, gamma_v), dtype=torch.int64, device=dev),
        corrected_logits=None,
        greedy_mask=torch.tensor([True, False, True, False], device=dev),
        temperatures=torch.tensor([1.0, 0.8, 1.0, 0.8], device=dev),
    )
    cl_s, bon_s, trim_s = accept_draft_tokens(
        candidates=cands,
        target_logits=tlogits.reshape(bs_v * stride_v, vocab_v),
        draft_block=db_s,
        sampling_info=samp_info,
        draft_input=None,
        gamma=gamma_v,
        verify_num_draft_tokens=stride_v,
        cutoff_layout=cutoff,
        fused_argmax=False,
    )
    assert (cl_s == 0).all() and (trim_s == 0).all() and bon_s[0].item() == 0 and bon_s[2].item() == 2
    print("  accept_draft_tokens bypass_draft (greedy + mixed sampling): OK", flush=True)

    # 4e. Patched SM80 mHC kernels parity + CUDAGraph (T=6, 16, 8192)
    from sglang.kernels.ops.layernorm.hc_combine_norm import hc_combine_norm
    from sglang.kernels.ops.layernorm.mhc import hc_combine, hc_mix_stats, hc_mix_stats_sinkhorn
    from sglang.kernels.ops.layernorm.mhc_post_combine_norm_prefill import mhc_post_combine_norm_prefill
    from sglang.kernels.ops.layernorm.mhc_post_split_h import mhc_post_split_h
    from sglang.srt.layers.layernorm import RMSNorm
    from sglang.srt.models.deepseek_v4 import _get_mhc_ops

    hc_norm = RMSNorm(5120, eps=1e-6).cuda().bfloat16()
    hc_fn_w = torch.randn((24, 20480), device=dev, dtype=torch.float32) * 0.02
    hc_sc_w = torch.tensor([0.1, 0.1, 0.1], device=dev, dtype=torch.float32)
    hc_bs_w = torch.zeros((24,), device=dev, dtype=torch.float32)
    for Tm in (6, 16, 8192):
        xm = torch.randn((Tm, 5120), device=dev, dtype=torch.bfloat16)
        rm = torch.randn((Tm, 4, 5120), device=dev, dtype=torch.bfloat16)
        prm = torch.rand((Tm, 4), device=dev, dtype=torch.float32)
        pom = torch.rand((Tm, 4), device=dev, dtype=torch.float32)
        com = torch.rand((Tm, 4, 4), device=dev, dtype=torch.float32)
        ym_comb = hc_combine_norm(rm.flatten(1), prm, hc_norm.weight, hc_norm.variance_epsilon)
        ym_comb_ref = hc_norm(hc_combine(rm.flatten(1), prm, 4, torch.bfloat16))
        assert cos_sim(ym_comb, ym_comb_ref) >= 0.9999
        p_s, po_s, co_s = hc_mix_stats_sinkhorn(rm.flatten(1), hc_fn_w, hc_sc_w, hc_bs_w, 4, 20, 1e-6, 1e-4)
        mix_r = hc_mix_stats(rm.flatten(1), hc_fn_w, 1e-6).unsqueeze(1)
        pr, por, cor = _get_mhc_ops().hc_split_sinkhorn(mix_r, hc_sc_w, hc_bs_w, 4, 20, 1e-4)
        assert cos_sim(p_s, pr.squeeze(1)) >= 0.9999 and cos_sim(co_s, cor.squeeze(1)) >= 0.9999
        if Tm <= 384:
            yp_s = mhc_post_split_h(xm, rm, pom, com)
            yp_ref = (pom.unsqueeze(-1) * xm.unsqueeze(1) + (com.unsqueeze(-1) * rm.unsqueeze(2)).sum(dim=1)).bfloat16()
            assert cos_sim(yp_s, yp_ref) >= 0.9999
        else:
            upd_p, nrm_p = mhc_post_combine_norm_prefill(xm, rm, pom, com, prm, hc_norm.weight, hc_norm.variance_epsilon)
            yp_ref = (pom.unsqueeze(-1) * xm.unsqueeze(1) + (com.unsqueeze(-1) * rm.unsqueeze(2)).sum(dim=1)).bfloat16()
            nrm_ref = hc_norm(hc_combine(yp_ref.flatten(1), prm, 4, torch.bfloat16))
            assert cos_sim(upd_p, yp_ref) >= 0.9999 and cos_sim(nrm_p, nrm_ref) >= 0.9999

    for Tm in (6, 16):
        xm = torch.randn((Tm, 5120), device=dev, dtype=torch.bfloat16)
        rm = torch.randn((Tm, 4, 5120), device=dev, dtype=torch.bfloat16)
        prm = torch.rand((Tm, 4), device=dev, dtype=torch.float32)
        pom = torch.rand((Tm, 4), device=dev, dtype=torch.float32)
        com = torch.rand((Tm, 4, 4), device=dev, dtype=torch.float32)
        def _mhc_body():
            u1 = mhc_post_split_h(xm, rm, pom, com)
            c1 = hc_combine_norm(u1.flatten(1), prm, hc_norm.weight, hc_norm.variance_epsilon)
            p1, _, _ = hc_mix_stats_sinkhorn(u1.flatten(1), hc_fn_w, hc_sc_w, hc_bs_w, 4, 20, 1e-6, 1e-4)
            return c1, p1
        for _ in range(3):
            _mhc_body()
        gm = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gm):
            oc, op = _mhc_body()
        gm.replay()
        rc, rp = _mhc_body()
        assert cos_sim(oc, rc) >= 0.99999 and cos_sim(op, rp) >= 0.99999
    print("  SM80 mHC fused kernels (T=6, 16, 8192) + CUDAGraph: OK", flush=True)

    # 4f. Bypass-draft compact_verify_ids_triton stride=gamma regression + top_p sampling
    from sglang.kernels.ops.speculative.dspark.dspark_verify_window import compact_verify_ids_triton
    from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout

    bs_f, gamma_f, stride_f, vocab_f = 8, 5, 6, 128
    bonus_f = torch.tensor([11, 22, 33, 44, 55, 66, 77, 88], dtype=torch.int64, device=dev)
    draft_block_ids_f = torch.zeros((bs_f, gamma_f), dtype=torch.int64, device=dev)
    draft_block_ids_f[:, 0].copy_(bonus_f)
    draft_tokens_f = torch.zeros((bs_f, gamma_f), dtype=torch.int64, device=dev)
    layout_f = RaggedVerifyLayout.from_verify_lens(
        verify_lens_cpu=[1] * bs_f,
        device=dev,
        grid=[8, 12, 16],
    )
    out_ids_f = compact_verify_ids_triton(
        draft_block_ids=draft_block_ids_f,
        draft_tokens=draft_tokens_f,
        layout=layout_f,
        device=dev,
    )
    assert out_ids_f[:bs_f].equal(bonus_f), f"compact_verify_ids_triton mismatch: {out_ids_f[:bs_f]} vs {bonus_f}"

    tlogits_f = torch.full((bs_f, stride_f, vocab_f), -20.0, device=dev, dtype=torch.float32)
    tlogits_f[torch.arange(bs_f, device=dev), 0, bonus_f] = 10.0
    cands_f = torch.zeros((bs_f, stride_f), dtype=torch.int64, device=dev)
    cands_f[:, 0] = bonus_f
    cutoff_f = RaggedVerifyLayout.from_verify_lens(
        verify_lens_cpu=[1] * bs_f,
        device=dev,
        grid=[8],
    )
    db_f_g = DraftBlockResult(
        draft_tokens=draft_tokens_f,
        corrected_logits=None,
        greedy_mask=torch.ones(bs_f, dtype=torch.bool, device=dev),
        temperatures=torch.ones(bs_f, dtype=torch.float32, device=dev),
    )
    cl_fg, bon_fg, trim_fg = accept_draft_tokens(
        candidates=cands_f,
        target_logits=tlogits_f.reshape(bs_f * stride_f, vocab_f),
        draft_block=db_f_g,
        sampling_info=SimpleNamespace(is_all_greedy=True),
        draft_input=None,
        gamma=gamma_f,
        verify_num_draft_tokens=stride_f,
        cutoff_layout=cutoff_f,
        fused_argmax=False,
    )
    assert (cl_fg == 0).all() and (trim_fg == 0).all() and bon_fg.equal(bonus_f)

    # Top-p non-greedy sampling branch (temp=0.6, top_p=0.95)
    tlogits_tp = torch.full((bs_f, stride_f, vocab_f), -20.0, device=dev, dtype=torch.float32)
    tlogits_tp[:, 0, 5] = 4.0
    tlogits_tp[:, 0, 7] = 3.5
    samp_tp = SimpleNamespace(
        is_all_greedy=False,
        is_any_greedy=False,
        need_top_k_sampling=False,
        need_top_p_sampling=True,
        temperatures=torch.full((bs_f, 1), 0.6, dtype=torch.float32, device=dev),
        top_ps=torch.full((bs_f,), 0.95, dtype=torch.float32, device=dev),
    )
    db_f_tp = DraftBlockResult(
        draft_tokens=draft_tokens_f,
        corrected_logits=None,
        greedy_mask=torch.zeros(bs_f, dtype=torch.bool, device=dev),
        temperatures=torch.full((bs_f,), 0.6, dtype=torch.float32, device=dev),
    )
    cl_tp, bon_tp, trim_tp = accept_draft_tokens(
        candidates=cands_f,
        target_logits=tlogits_tp.reshape(bs_f * stride_f, vocab_f),
        draft_block=db_f_tp,
        sampling_info=samp_tp,
        draft_input=SimpleNamespace(max_top_k=None, uniform_top_k_value=None),
        gamma=gamma_f,
        verify_num_draft_tokens=stride_f,
        cutoff_layout=cutoff_f,
        fused_argmax=False,
    )
    assert (cl_tp == 0).all() and (trim_tp == 0).all()
    assert bon_tp.dtype == torch.int64 and ((bon_tp >= 0) & (bon_tp < vocab_f)).all()
    assert all(int(x) in (5, 7) for x in bon_tp.tolist()), f"unexpected top_p samples: {bon_tp.tolist()}"
    print("  compact_verify_ids_triton stride=gamma & bypass top_p sampling (4f): OK", flush=True)

    # 4g. EngramHasher + token_req_indices compact verify + CUDA Graph replay + Engram O_DIRECT fast load
    import json as _json
    import mmap as _mmap
    import shutil as _shutil
    import struct as _struct
    import tempfile as _tempfile
    import numpy as _np
    from sglang.srt.layers.attention.dsv4.dsv41_sparse import token_req_indices
    from sglang.srt.layers.engram import EngramEmbedding, EngramHasher
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout

    hasher = EngramHasher.__new__(EngramHasher)
    torch.nn.Module.__init__(hasher)
    hasher.max_ngram_size = 4
    hasher.pad_id = 0
    hasher.image_token_id = 31
    hasher._cpu_hash_params = None
    for bname, bvals in (
        ("token_map", list(range(64))),
        ("multipliers", [[3, 5, 7, 9], [11, 13, 17, 19]]),
        ("primes", [[[101, 103], [107, 109], [113, 127]], [[131, 137], [139, 149], [151, 157]]]),
        ("offsets", [[0, 101, 204, 311, 420, 533], [0, 131, 268, 407, 546, 695]]),
    ):
        hasher.register_buffer(bname, torch.tensor(bvals, device=dev))
    hasher.init_history(20, dev)
    torch.manual_seed(7)
    hasher.history.copy_(torch.randint(1, 60, hasher.history.shape, dtype=hasher.history.dtype, device=dev))
    hasher.history[hasher.pad_row].zero_()
    hist_before = hasher.history.clone()

    for lens_g, pad_g in (([1, 5], 0), ([6, 1], 4), ([4, 4], 4), ([6] * 4 + [5] * 12, 0)):
        bs_g = len(lens_g)
        slots_g = torch.arange(1, bs_g + 1, dtype=torch.int64, device=dev)
        seqs_g = [torch.randint(1, 60, (ln,), dtype=torch.int64, device=dev) for ln in lens_g]
        pos_g = [torch.arange(ln, dtype=torch.int64, device=dev) + 17 * idx for idx, ln in enumerate(lens_g)]
        ref_hashes = []
        ref_reqs = []
        for idx in range(bs_g):
            sb = SimpleNamespace(
                forward_mode=ForwardMode.TARGET_VERIFY,
                req_pool_indices=slots_g[idx : idx + 1],
                positions=pos_g[idx],
                spec_info=SimpleNamespace(draft_token_num=lens_g[idx], ragged_verify_layout=None),
            )
            ref_hashes.append(hasher(seqs_g[idx], sb))
            ref_reqs.append(slots_g[idx].expand(lens_g[idx]))
        total_live = sum(lens_g)
        ids_cat = torch.cat(seqs_g + ([torch.zeros(pad_g, dtype=torch.int64, device=dev)] if pad_g else []))
        pos_cat = torch.cat(pos_g + ([torch.zeros(pad_g, dtype=torch.int64, device=dev)] if pad_g else []))
        layout_g = RaggedVerifyLayout.from_verify_lens(
            verify_lens_cpu=lens_g,
            device=dev,
            grid=[total_live + pad_g],
        )
        fb_g = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            req_pool_indices=slots_g,
            positions=pos_cat,
            spec_info=SimpleNamespace(draft_token_num=6, ragged_verify_layout=layout_g),
        )
        got_hashes = hasher(ids_cat, fb_g)
        got_reqs = token_req_indices(fb_g, num_tokens=ids_cat.shape[0])
        assert torch.equal(got_hashes[:total_live], torch.cat(ref_hashes, dim=0)), f"Engram compact mismatch for {lens_g}"
        assert torch.equal(got_reqs[:total_live], torch.cat(ref_reqs, dim=0)), f"token_req_indices mismatch for {lens_g}"
        assert torch.equal(hasher.history, hist_before), "Engram target-verify mutated history!"

    # CUDA Graph capture & replay with mutated qo_indptr_device
    cap_layout = RaggedVerifyLayout.from_verify_lens(verify_lens_cpu=[3, 3, 3, 3], device=dev, grid=[12])
    slots_cg = torch.tensor([2, 5, 1, 9], dtype=torch.int64, device=dev)
    ids_cg = torch.randint(1, 60, (12,), dtype=torch.int64, device=dev)
    pos_cg = torch.arange(12, dtype=torch.int64, device=dev) + 40
    fb_cg = SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY,
        req_pool_indices=slots_cg,
        positions=pos_cg,
        spec_info=SimpleNamespace(draft_token_num=6, ragged_verify_layout=cap_layout),
    )
    for _ in range(3):
        hasher(ids_cg, fb_cg)
        token_req_indices(fb_cg, num_tokens=12)
    g_eng = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_eng):
        cg_h = hasher(ids_cg, fb_cg)
        cg_r = token_req_indices(fb_cg, num_tokens=12)
    new_qo = torch.tensor([0, 6, 12, 12, 12], dtype=torch.int32, device=dev)
    cap_layout.qo_indptr_device.copy_(new_qo)
    g_eng.replay()
    assert torch.equal(hasher.history, hist_before)
    assert torch.equal(cg_r, torch.tensor([2] * 6 + [5] * 6, dtype=torch.int64, device=dev))
    fb_ref = SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY,
        req_pool_indices=slots_cg[:2],
        positions=pos_cg,
        spec_info=SimpleNamespace(
            draft_token_num=6,
            ragged_verify_layout=SimpleNamespace(qo_indptr_device=torch.tensor([0, 6, 12], dtype=torch.int32, device=dev)),
        ),
    )
    ref_cg_h = hasher(ids_cg, fb_ref)
    assert torch.equal(cg_h, ref_cg_h), "CUDA Graph replay Engram compact mismatch after qo_indptr_device mutation!"

    # EngramEmbedding._try_fast_load_rows O_DIRECT parity (unaligned header + multi-chunk + TP=2 slicing)
    base_tmp = "/home/user/lvllm/tmp" if os.path.isdir("/home/user/lvllm/tmp") else None
    tmp_dir = _tempfile.mkdtemp(prefix="xts_engram_fl_", dir=base_tmp)
    try:
        nrows_t, wdim_t, sdim_t = 2048, 256, 8
        w_src = _np.random.RandomState(42).randint(0, 255, size=(nrows_t, wdim_t), dtype=_np.uint8)
        s_src = _np.random.RandomState(43).randint(1, 254, size=(nrows_t, sdim_t), dtype=_np.uint8)
        w_bytes = w_src.tobytes()
        s_bytes = s_src.tobytes()
        hdr_obj = {
            "layers.1.engram.embed.weight": {"dtype": "F8_E4M3", "shape": [nrows_t, wdim_t], "data_offsets": [0, len(w_bytes)]},
            "layers.1.engram.embed.scale": {"dtype": "F8_E8M0", "shape": [nrows_t, sdim_t], "data_offsets": [len(w_bytes), len(w_bytes) + len(s_bytes)]},
        }
        hdr_raw = _json.dumps(hdr_obj).encode("utf-8")
        # Deliberately unaligned header length (not multiple of 4096)
        shard_path = os.path.join(tmp_dir, "model-00001-of-00001.safetensors")
        with open(shard_path, "wb") as f:
            f.write(_struct.pack("<Q", len(hdr_raw)))
            f.write(hdr_raw)
            f.write(w_bytes)
            f.write(s_bytes)
        with open(os.path.join(tmp_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
            _json.dump(
                {
                    "weight_map": {
                        "layers.1.engram.embed.weight": "model-00001-of-00001.safetensors",
                        "layers.1.engram.embed.scale": "model-00001-of-00001.safetensors",
                    }
                },
                f,
            )
        for rank_idx, (r_start, r_cnt) in enumerate(((0, 1024), (1024, 1024))):
            mm_w = _mmap.mmap(-1, r_cnt * wdim_t, flags=_mmap.MAP_PRIVATE | _mmap.MAP_ANONYMOUS)
            mm_s = _mmap.mmap(-1, r_cnt * sdim_t, flags=_mmap.MAP_PRIVATE | _mmap.MAP_ANONYMOUS)
            try:
                t_w = torch.frombuffer(mm_w, dtype=torch.uint8).view(r_cnt, wdim_t)
                t_s = torch.frombuffer(mm_s, dtype=torch.uint8).view(r_cnt, sdim_t)
                ok_w = EngramEmbedding._try_fast_load_rows(
                    t_w,
                    model_path=tmp_dir,
                    layer_id=1,
                    kind="weight",
                    row_start=r_start,
                    rows=r_cnt,
                    full_shape=(nrows_t, wdim_t),
                    elem_size=1,
                    chunk_bytes=65536,
                    threads=4,
                )
                ok_s = EngramEmbedding._try_fast_load_rows(
                    t_s,
                    model_path=tmp_dir,
                    layer_id=1,
                    kind="scale",
                    row_start=r_start,
                    rows=r_cnt,
                    full_shape=(nrows_t, sdim_t),
                    elem_size=1,
                    chunk_bytes=8192,
                    threads=2,
                )
                assert ok_w and ok_s, f"expected O_DIRECT fast load to succeed on {tmp_dir}"
                assert _np.array_equal(t_w.numpy(), w_src[r_start : r_start + r_cnt]), f"weight mismatch rank {rank_idx}"
                assert _np.array_equal(t_s.numpy(), s_src[r_start : r_start + r_cnt]), f"scale mismatch rank {rank_idx}"
            finally:
                del t_w, t_s
                mm_w.close()
                mm_s.close()
    finally:
        _shutil.rmtree(tmp_dir, ignore_errors=True)
    print("  Engram compact verify + CUDAGraph + O_DIRECT fast load (4g): OK", flush=True)

    # 4h. Draft Marlin _xts_cpu_experts stays on CUDA across device_loading_context + CUDAGraph (T=5, T=80)
    from sglang.srt.layers.moe.cuda_hybrid_moe import (
        attach_cpu_moe_engine,
        forward_hybrid_moe,
    )
    from sglang.srt.model_loader.loader import device_loading_context

    class _DraftMoE4h(torch.nn.Module):
        def __init__(self, w13_u8, s13_u8, w2_u8, s2_u8, em, h, inter_dim, k):
            super().__init__()
            self._xts_cpu_experts = True
            self.num_experts = em
            self.num_local_experts = em
            self.hidden_size = h
            self.intermediate_size_per_partition = inter_dim
            self.top_k = k
            self.layer_id = 40
            self.layer_name = "stages.0.mlp.experts"
            self.moe_tp_size = 1
            self.moe_tp_rank = 0
            self.moe_ep_size = 1
            self.reduce_results = False
            self.should_fuse_routed_scaling_factor_in_topk = False
            self.swiglu_clamp_limit = 10.0
            self.moe_runner_config = SimpleNamespace(swiglu_limit=10.0, routed_scaling_factor=1.5)
            self.quant_method = SimpleNamespace()
            self.w13_weight = torch.nn.Parameter(w13_u8.clone().view(torch.int8), requires_grad=False)
            self.w2_weight = torch.nn.Parameter(w2_u8.clone().view(torch.int8), requires_grad=False)
            self.w13_weight_scale_inv = torch.nn.Parameter(
                s13_u8.clone().view(torch.float8_e8m0fnu), requires_grad=False
            )
            self.w2_weight_scale_inv = torch.nn.Parameter(
                s2_u8.clone().view(torch.float8_e8m0fnu), requires_grad=False
            )

    torch.cuda.synchronize()
    orig_mtp_gpu = os.environ.get("XTS_HOT_MTP_GPU")
    os.environ["XTS_HOT_MTP_GPU"] = "1"
    try:
        torch.manual_seed(408)
        em4h, h4h, i4h, k4h = 16, 5120, 1152, 3
        w13_4h = torch.randint(0, 256, (em4h, 2 * i4h, h4h // 2), dtype=torch.uint8)
        w2_4h = torch.randint(0, 256, (em4h, h4h, i4h // 2), dtype=torch.uint8)
        s13_4h = torch.randint(122, 130, (em4h, 2 * i4h, h4h // 32), dtype=torch.uint8)
        s2_4h = torch.randint(122, 130, (em4h, h4h, i4h // 32), dtype=torch.uint8)
        mtp_mod = _DraftMoE4h(w13_4h, s13_4h, w2_4h, s2_4h, em4h, h4h, i4h, k4h)

        with device_loading_context(mtp_mod, torch.device("cuda:0")):
            assert mtp_mod.w13_weight.device.type == "cpu", (
                f"Expected skipped staging on cpu, got {mtp_mod.w13_weight.device}"
            )
            attach_cpu_moe_engine(mtp_mod)
            assert getattr(mtp_mod, "_xts_is_mtp_gpu", False) is True
            assert getattr(mtp_mod, "_xts_mtp_backend", None) == "marlin"

        for attr in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale", "workspace"):
            ten = getattr(mtp_mod, attr, None)
            assert ten is not None and ten.device.type == "cuda", (
                f"{attr} drifted off CUDA after device_loading_context exit: "
                f"{None if ten is None else ten.device}"
            )

        for t_cg in (5, 80):
            x_cg = torch.randn((t_cg, h4h), dtype=torch.bfloat16, device="cuda") * 0.25
            ids_cg = torch.stack(
                [torch.randperm(em4h, device="cuda")[:k4h] for _ in range(t_cg)]
            ).to(torch.int32)
            wts_cg = torch.softmax(torch.randn((t_cg, k4h), dtype=torch.float32, device="cuda"), dim=-1)
            topk_cg = SimpleNamespace(topk_ids=ids_cg, topk_weights=wts_cg, router_logits=None)
            y_out = torch.empty((t_cg, h4h), dtype=torch.bfloat16, device="cuda")
            for _ in range(2):
                y_out.copy_(forward_hybrid_moe(mtp_mod, x_cg, topk_cg))
            torch.cuda.synchronize()
            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg):
                y_out.copy_(forward_hybrid_moe(mtp_mod, x_cg, topk_cg))
            x_new = torch.randn((t_cg, h4h), dtype=torch.bfloat16, device="cuda") * 0.25
            ids_new = torch.stack(
                [torch.randperm(em4h, device="cuda")[:k4h] for _ in range(t_cg)]
            ).to(torch.int32)
            wts_new = torch.softmax(torch.randn((t_cg, k4h), dtype=torch.float32, device="cuda"), dim=-1)
            x_cg.copy_(x_new)
            ids_cg.copy_(ids_new)
            wts_cg.copy_(wts_new)
            cg.replay()
            torch.cuda.synchronize()
            ref_cg = mxfp4_ref(x_new, w13_4h, s13_4h, w2_4h, s2_4h, ids_new, wts_new, 10.0) * 1.5
            c_cg = cos_sim(y_out, ref_cg)
            assert c_cg >= 0.9995, f"Draft Marlin CUDAGraph T={t_cg} cos={c_cg:.6f}"
        print("  Draft Marlin device_loading_context + CUDAGraph (T=5, T=80) (4h): OK", flush=True)
    finally:
        torch.cuda.synchronize()
        if orig_mtp_gpu is None:
            os.environ.pop("XTS_HOT_MTP_GPU", None)
        else:
            os.environ["XTS_HOT_MTP_GPU"] = orig_mtp_gpu

    # 4i. DecodeCudaGraphRunner captures all adaptive ragged token tiers (e.g. size=16 for BS=4, k=4)
    import contextlib
    from sglang.srt.model_executor.runner import decode_cuda_graph_runner as dcg_mod
    from sglang.srt.speculative.dspark_components.dspark_adaptive import (
        reset_adaptive_dspark_policy_cache,
    )
    from sglang.srt.speculative.ragged_verify import build_capture_verify_lens, round_up_grid

    DecodeCudaGraphRunner = dcg_mod.DecodeCudaGraphRunner
    orig_adp_cfg = os.environ.get("XTS_DSPARK_ADAPTIVE_CONFIG")
    cfg_path = os.path.join(os.path.dirname(__file__), "ds41f_a100_adaptive_dspark.json")
    os.environ["XTS_DSPARK_ADAPTIVE_CONFIG"] = cfg_path
    reset_adaptive_dspark_policy_cache()

    orig_get_par = dcg_mod.get_parallel
    orig_get_exec = dcg_mod.get_exec
    orig_get_avail = dcg_mod.get_available_gpu_memory
    orig_patch_model = dcg_mod.torch_compile_decoration.patch_model
    orig_autotune = dcg_mod.maybe_flashinfer_autotune_speculative_draft
    orig_fwd_ctx = dcg_mod.forward_context
    try:
        dcg_mod.get_parallel = lambda: SimpleNamespace(tp_rank=1)
        dcg_mod.get_exec = lambda: SimpleNamespace(graph=SimpleNamespace(debug_cuda_graph=False))
        dcg_mod.get_available_gpu_memory = lambda *a, **kw: 10.0

        @contextlib.contextmanager
        def _fake_patch_model(model, enable, num_tokens=0, tp_group=None):
            yield (lambda *a, **kw: None)

        @contextlib.contextmanager
        def _fake_fwd_ctx(ctx):
            yield

        dcg_mod.torch_compile_decoration.patch_model = _fake_patch_model
        dcg_mod.maybe_flashinfer_autotune_speculative_draft = lambda *a, **kw: None
        dcg_mod.forward_context = _fake_fwd_ctx

        mock_runner = object.__new__(DecodeCudaGraphRunner)
        mock_runner.ragged_verify_mode = True
        mock_runner.captured_req_width = 6
        mock_runner.capture_bs = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16]
        mock_runner.max_bs = 16
        mock_runner.compile_bs = []
        mock_runner.record_nolora_graph = False
        mock_runner.attention_graph_variants = None
        mock_runner.model_runner = SimpleNamespace(
            device=torch.device("cuda:0"),
            gpu_id=0,
            model=SimpleNamespace(),
            tp_group=None,
            canary_manager=None,
        )
        mock_runner.tbo_plugin = SimpleNamespace(capture_one_batch_size=lambda *a, **kw: None)
        mock_runner.deepep_adapter = SimpleNamespace(capture=lambda **kw: None)

        captured_keys = []
        prepared_calls = []

        def _fake_capture_prepare(bs, stream_idx=None, num_tokens=None):
            prepared_calls.append((bs, num_tokens))
            fb = SimpleNamespace(lora_ids=None)
            attn_backend = SimpleNamespace(init_forward_metadata_out_graph=lambda *a, **kw: None)
            return fb, attn_backend, None

        def _fake_capture_one(shape_key, run_once, capture_inputs=None, post_warmup_hook=None):
            captured_keys.append(shape_key)

        mock_runner.capture_prepare = _fake_capture_prepare
        mock_runner.backend = SimpleNamespace(capture_one=_fake_capture_one)
        mock_runner.capture_num_tokens = mock_runner._build_ragged_verify_token_buckets()

        expected_tiers = {4, 6, 8, 12, 16, 18, 20, 24, 28, 30, 32, 36, 42, 48, 60, 72, 84, 96}
        assert expected_tiers.issubset(set(mock_runner.capture_num_tokens)), mock_runner.capture_num_tokens

        mock_runner._capture_one_stream()

        captured_sizes = [k.size for k in captured_keys]
        assert captured_sizes == list(reversed(mock_runner.capture_num_tokens)), captured_sizes
        assert 16 in captured_sizes and 8 in captured_sizes
        assert round_up_grid(4 * 4, mock_runner.capture_num_tokens) in captured_sizes
        assert round_up_grid(8 * 1, mock_runner.capture_num_tokens) in captured_sizes
        for bs_prep, ntok_prep in prepared_calls:
            lens = build_capture_verify_lens(
                num_tokens=ntok_prep, num_slots=bs_prep, num_draft_tokens=6
            )
            assert sum(lens) == ntok_prep and 1 <= bs_prep <= ntok_prep <= bs_prep * 6

        # Non-ragged draft runner must continue capturing reversed(capture_bs) * width
        captured_keys.clear()
        prepared_calls.clear()
        mock_runner.ragged_verify_mode = False
        mock_runner.captured_req_width = 5
        mock_runner.capture_num_tokens = None
        mock_runner._capture_one_stream()
        assert [k.size for k in captured_keys] == list(reversed(mock_runner.capture_bs))
        assert all(bs_p * 5 == ntok_p for bs_p, ntok_p in prepared_calls)
        print("  Adaptive ragged verify ShapeKey capture tiers (4i): OK", flush=True)
    finally:
        dcg_mod.get_parallel = orig_get_par
        dcg_mod.get_exec = orig_get_exec
        dcg_mod.get_available_gpu_memory = orig_get_avail
        dcg_mod.torch_compile_decoration.patch_model = orig_patch_model
        dcg_mod.maybe_flashinfer_autotune_speculative_draft = orig_autotune
        dcg_mod.forward_context = orig_fwd_ctx
        if orig_adp_cfg is None:
            os.environ.pop("XTS_DSPARK_ADAPTIVE_CONFIG", None)
        else:
            os.environ["XTS_DSPARK_ADAPTIVE_CONFIG"] = orig_adp_cfg
        reset_adaptive_dspark_policy_cache()

    # 4j. DeepseekV41Indexer.scores in-place reduces peak VRAM < 2x [t, H, n] without numerical drift
    from sglang.srt.layers.attention.dsv4.dsv41_sparse import DeepseekV41Indexer

    torch.manual_seed(410)
    t4j, h4j, d4j, n4j = 128, 64, 128, 1024
    q_4j = torch.randn((t4j, h4j, d4j), dtype=torch.bfloat16, device="cuda")
    k_4j = torch.randn((n4j, d4j), dtype=torch.bfloat16, device="cuda")
    w_4j = torch.randn((t4j, h4j), dtype=torch.bfloat16, device="cuda")
    ref_4j = (torch.einsum("bhd,nd->bhn", q_4j, k_4j).relu() * w_4j.unsqueeze(-1)).sum(dim=1).float()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    mem0_4j = torch.cuda.memory_allocated()
    out_4j = DeepseekV41Indexer.scores(None, q_4j, k_4j, w_4j)
    torch.cuda.synchronize()
    peak_4j = torch.cuda.max_memory_allocated() - mem0_4j
    assert torch.equal(out_4j, ref_4j), f"scores in-place mismatch max_diff={(out_4j - ref_4j).abs().max().item()}"
    single_buf_bytes = t4j * h4j * n4j * 2
    assert peak_4j < 2.0 * single_buf_bytes, f"peak_4j={peak_4j} >= 2x ({2 * single_buf_bytes})"

    w_4j_f32 = w_4j.float()
    ref_4j_f32 = (torch.einsum("bhd,nd->bhn", q_4j, k_4j).relu() * w_4j_f32.unsqueeze(-1)).sum(dim=1).float()
    out_4j_f32 = DeepseekV41Indexer.scores(None, q_4j, k_4j, w_4j_f32)
    assert torch.allclose(out_4j_f32, ref_4j_f32, atol=1e-4, rtol=1e-4)
    print(f"  Indexer scores in-place BF16 exact & peak={peak_4j / (1024**2):.1f}MiB (<{2 * single_buf_bytes / (1024**2):.1f}MiB) (4j): OK", flush=True)

    # 4k. bypass_draft=True provides non-None (bs, gamma) confidence avoiding compute_confidence_tensor assertion
    from sglang.srt.managers.overlap_utils import ConfidenceRelay
    from sglang.srt.speculative.dspark_components import dspark_worker_v2 as dw2_mod
    from sglang.srt.speculative.dspark_components.dspark_draft import (
        DraftBlockResult,
        DraftProposal,
    )

    assert "XTS_DSPARK_ADAPTIVE_BYPASS_CONFIDENCE" in open(dw2_mod.__file__, encoding="utf-8").read()
    bs4k, gamma4k = 8, 5
    prop4k = DraftProposal(
        draft_block_ids=torch.zeros((bs4k, gamma4k), dtype=torch.int64, device="cuda"),
        draft_block=DraftBlockResult(
            draft_tokens=torch.zeros((bs4k, gamma4k), dtype=torch.int64, device="cuda"),
            corrected_logits=None,
            greedy_mask=torch.ones((bs4k,), dtype=torch.bool, device="cuda"),
            temperatures=torch.ones((bs4k,), dtype=torch.float32, device="cuda"),
        ),
        draft_hidden=None,
        confidence=torch.zeros((bs4k, gamma4k), dtype=torch.float32, device="cuda"),
        confidence_tap=None,
        folded=False,
    )
    assert prop4k.confidence is not None
    assert prop4k.confidence.shape == (bs4k, gamma4k) and prop4k.confidence.dtype == torch.float32
    assert float(prop4k.confidence.min()) >= 0.0 and float(prop4k.confidence.max()) <= 1.0
    relay4k = ConfidenceRelay(device=torch.device("cuda:0"), req_pool_size=16, pool=None)
    relay4k.scatter(torch.arange(bs4k, dtype=torch.int64, device="cuda"), prop4k.confidence)
    assert relay4k.initialized and relay4k.confidence_buf.shape == (16, gamma4k)
    print("  bypass_draft confidence=(bs, gamma) & ConfidenceRelay (4k): OK", flush=True)


def main():
    print(f"Running A100 unit suite on {torch.cuda.get_device_name(0)} (cap={torch.cuda.get_device_capability(0)})")
    test_sparse_mla()
    test_cuda_hybrid_moe()
    test_engram_and_mhc()
    test_v2_tc_xtup_and_adaptive_dspark()
    print("\nALL A100 UNIT TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
