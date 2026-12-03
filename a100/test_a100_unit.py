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
    print("\n=== Test 2: cuda_hybrid_moe (E=128, Tile-Ring 48, CPU Decode, TP/Scaling) ===", flush=True)
    from sglang.srt.layers.moe.cuda_hybrid_moe import (
        attach_cpu_moe_engine,
        forward_hybrid_moe,
        prealloc_tile_ring,
    )

    E, H, I, K = 128, 5120, 1152, 6
    torch.manual_seed(77)
    w13_u8 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8)
    w2_u8 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8)
    s13_u8 = torch.randint(122, 130, (E, 2 * I, H // 32), dtype=torch.uint8)
    s2_u8 = torch.randint(122, 130, (E, H, I // 32), dtype=torch.uint8)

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
        torch.device("cuda:0"), H, I, layer._xts_shard_geo, tile_e=48, nslots=2
    )
    ring_gib = (torch.cuda.memory_allocated() - mem0) / (1024 ** 3)
    print(f"  Tile-Ring allocated VRAM: {ring_gib:.3f} GiB (expected <= 1.40 GiB)", flush=True)
    assert ring_gib <= 1.50

    # Tile-Ring GPU Prefill (T=128 with -1 masked slots, and T=512)
    for T in (128, 512):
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
        y_ref = mxfp4_ref(x, w13_u8, s13_u8, w2_u8, s2_u8, ids_clean, wts_clean, 10.0) * 1.5
        assert not torch.isnan(y_gpu).any(), f"NaN in Tile-Ring prefill T={T}"
        c = cos_sim(y_gpu, y_ref)
        ms = bench_ms(lambda: forward_hybrid_moe(layer, x, topk_out), warmup=2, iters=6)
        print(
            f"  Tile-Ring Prefill T={T:3d} E={E} TILE_E=48: cos={c:.6f} peak_vram_delta={peak_gib:.3f}GiB {ms:.2f}ms/L",
            flush=True,
        )
        assert c >= 0.9995 and peak_gib <= 1.80

    # CPU Decode eager (T=1, 4) + CUDAGraph dual-input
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
        layer_name="mtp.0.ffn.experts",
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
    os.environ["XTS_HOT_MTP_GPU"] = "0"


def main():
    print(f"Running A100 unit suite on {torch.cuda.get_device_name(0)} (cap={torch.cuda.get_device_capability(0)})")
    test_sparse_mla()
    test_cuda_hybrid_moe()
    print("\nALL A100 UNIT TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
