#!/usr/bin/env python3
"""Offline GPU2 verification for DSPARK GPU-resident draft MoE (E=128, K=3)
with MUSA Graph capture/replay + TARGET_VERIFY short-decode indexer kernel."""
import time
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

import sglang.srt.layers.moe.qfnmx_cpu_moe as qcm
from sglang.srt.layers.moe.hot_expert_pool import (
    LayerHotPool,
    _get_dev_state,
    forward_gpu_all_resident_fp8,
)


def _dequant_mxfp4_ref(w_u8, s_u8):
    # w_u8: [N, K//2] uint8 (packed 4-bit FP4 E2M1), s_u8: [N, K//32] uint8 (E8M0)
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
    )
    lo = lut[(w_u8 & 0x0F).long()]
    hi = lut[((w_u8 >> 4) & 0x0F).long()]
    w = torch.stack([lo, hi], dim=-1).reshape(w_u8.shape[0], -1)
    s = torch.pow(2.0, s_u8.to(torch.float32) - 127.0).repeat_interleave(32, dim=-1)
    return w * s


def _cpu_ref_moe(x_bf16, ids, wts, w13_u8, s13_u8, w2_u8, s2_u8, swiglu_limit=10.0):
    x = x_bf16.cpu().float()
    ids_c = ids.cpu()
    wts_c = wts.cpu().float()
    T, H = x.shape
    K = ids_c.shape[1]
    out = torch.zeros(T, H, dtype=torch.float32)
    cache = {}
    for t in range(T):
        for k in range(K):
            e = int(ids_c[t, k])
            if e < 0:
                continue
            if e not in cache:
                cache[e] = (
                    _dequant_mxfp4_ref(w13_u8[e], s13_u8[e]),
                    _dequant_mxfp4_ref(w2_u8[e], s2_u8[e]),
                )
            w13, w2 = cache[e]
            gu = x[t] @ w13.T
            I = gu.shape[0] // 2
            g = torch.clamp(gu[:I], max=swiglu_limit)
            u = torch.clamp(gu[I:], min=-swiglu_limit, max=swiglu_limit)
            act = F.silu(g) * u
            out[t] += wts_c[t, k] * (act @ w2.T)
    return out


def test_draft_gpu_moe_and_graph():
    device = torch.device("musa:0")
    E, H, I, K = 128, 5120, 2304, 3
    torch.manual_seed(42)

    w13_u8 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8)
    w2_u8 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8)
    s13_u8 = torch.randint(120, 126, (E, 2 * I, H // 32), dtype=torch.uint8)
    s2_u8 = torch.randint(120, 126, (E, H, I // 32), dtype=torch.uint8)

    t0 = time.perf_counter()
    pool = LayerHotPool(
        layer_id=10000,
        num_experts=E,
        num_slots=E,
        seed_experts=list(range(E)),
        H=H,
        I=I,
        device=device,
        w13_cpu=w13_u8,
        w2_cpu=w2_u8,
        s13_u8_cpu=s13_u8,
        s2_u8_cpu=s2_u8,
        window=0,
        static=True,
    )
    _get_dev_state(device, H, I, max_p=192, max_t=32)
    torch.musa.synchronize()
    print(f"[init] E={E} all-resident FP8 pool loaded in {time.perf_counter()-t0:.2f}s, "
          f"mem={torch.musa.memory_allocated()/1024**2:.1f} MiB", flush=True)

    for T in (1, 4):
        x1 = torch.randn(T, H, device=device, dtype=torch.bfloat16) * 0.25
        ids1 = torch.randint(0, E, (T, K), device=device, dtype=torch.int32)
        wts1 = torch.softmax(torch.randn(T, K, device=device, dtype=torch.float32), dim=-1)

        # Eager warmup + parity
        y1 = forward_gpu_all_resident_fp8(pool, x1, ids1, wts1, swiglu_limit=10.0)
        torch.musa.synchronize()
        ref1 = _cpu_ref_moe(x1, ids1, wts1, w13_u8, s13_u8, w2_u8, s2_u8, swiglu_limit=10.0)
        cos1 = F.cosine_similarity(y1.cpu().float().flatten(), ref1.flatten(), dim=0).item()
        print(f"[eager T={T}] cos={cos1:.6f}", flush=True)
        assert cos1 > 0.9995, f"eager parity failed: cos={cos1}"

        # MUSA Graph capture + two-input write-verify replay
        gx = x1.clone()
        gids = ids1.clone()
        gwts = wts1.clone()
        gout = torch.empty_like(gx)
        # Warmup on stream
        forward_gpu_all_resident_fp8(pool, gx, gids, gwts, swiglu_limit=10.0, out_buf=gout)
        torch.musa.synchronize()

        g = torch.musa.MUSAGraph()
        with torch.musa.graph(g):
            forward_gpu_all_resident_fp8(pool, gx, gids, gwts, swiglu_limit=10.0, out_buf=gout)
        torch.musa.synchronize()

        # Input A
        gout.zero_()
        g.replay()
        torch.musa.synchronize()
        out_a = gout.clone()
        cos_a = F.cosine_similarity(out_a.cpu().float().flatten(), ref1.flatten(), dim=0).item()

        # Input B (distinct activations, experts, weights)
        x2 = torch.randn(T, H, device=device, dtype=torch.bfloat16) * 0.25
        ids2 = torch.randint(0, E, (T, K), device=device, dtype=torch.int32)
        wts2 = torch.softmax(torch.randn(T, K, device=device, dtype=torch.float32), dim=-1)
        ref2 = _cpu_ref_moe(x2, ids2, wts2, w13_u8, s13_u8, w2_u8, s2_u8, swiglu_limit=10.0)
        gx.copy_(x2)
        gids.copy_(ids2)
        gwts.copy_(wts2)
        gout.zero_()
        g.replay()
        torch.musa.synchronize()
        out_b = gout.clone()
        cos_b = F.cosine_similarity(out_b.cpu().float().flatten(), ref2.flatten(), dim=0).item()
        diff_ab = (out_a.float() - out_b.float()).abs().max().item()

        # Timing inside graph
        iters = 100
        torch.musa.synchronize()
        ts = time.perf_counter()
        for _ in range(iters):
            g.replay()
        torch.musa.synchronize()
        ms = (time.perf_counter() - ts) * 1000.0 / iters
        print(f"[graph T={T}] cos_a={cos_a:.6f} cos_b={cos_b:.6f} diff_ab={diff_ab:.3f} lat={ms:.3f} ms/layer (3L={ms*3:.3f} ms)", flush=True)
        assert cos_a > 0.9995 and cos_b > 0.9995 and diff_ab > 1e-2


@triton.jit
def _short_decode_slots_kernel(
    req_ptr, pos_ptr, r2t_ptr, out_ptr,
    stride_r2t, stride_out,
    RATIO: tl.constexpr, TOPK: tl.constexpr,
):
    b = tl.program_id(0)
    req = tl.load(req_ptr + b).to(tl.int64)
    pos = tl.load(pos_ptr + b).to(tl.int64)
    n_vis = (pos + 1) // RATIO
    j = tl.arange(0, TOPK)
    mask = j < n_vis
    tok = tl.load(r2t_ptr + req * stride_r2t + j * RATIO, mask=mask, other=0).to(tl.int32)
    slot = tl.where(mask, tok // RATIO, -1)
    tl.store(out_ptr + b * stride_out + j, slot)


def test_verify_short_indexer():

    device = torch.device("musa:0")
    r2t = torch.arange(4 * 2048, device=device, dtype=torch.int32).reshape(4, 2048) * 2
    req = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3], device=device, dtype=torch.int32)
    pos = torch.tensor(
        [10, 11, 12, 13, 14, 100, 101, 102, 103, 104, 510, 511, 512, 513, 514, 0, 1, 2, 3, 4],
        device=device,
        dtype=torch.int32,
    )
    for ratio in (1, 2):
        # clamp pos so (pos+1)//ratio <= 512
        pos_r = torch.clamp(pos, max=512 * ratio - 1)
        out = torch.full((20, 512), -99, device=device, dtype=torch.int32)
        _short_decode_slots_kernel[(20,)](
            req, pos_r, r2t, out, r2t.stride(0), out.stride(0), ratio, 512, num_warps=4
        )
        torch.musa.synchronize()
        j = torch.arange(512, device=device)
        n_vis = (pos_r.to(torch.int64) + 1) // ratio
        valid = j[None, :] < n_vis[:, None]
        ref = torch.where(valid, r2t[req.long()[:, None], (j * ratio)[None, :]] // ratio, -1).to(torch.int32)
        assert torch.equal(out, ref), f"verify indexer mismatch for ratio={ratio}"
        print(f"[verify-indexer ratio={ratio}] 20 verify rows bit-exact PASS", flush=True)


if __name__ == "__main__":
    test_draft_gpu_moe_and_graph()
    test_verify_short_indexer()
    print("ALL PASS", flush=True)
