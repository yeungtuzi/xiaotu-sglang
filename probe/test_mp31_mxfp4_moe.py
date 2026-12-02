#!/usr/bin/env python3
"""GPU2 correctness (two-input write-verify, CPU MXFP4 parity, MUSA Graph)
and latency benchmark for native MP31 4-bit MXFP4 MoE kernel vs FP8 Triton."""
import ctypes
import time
import torch
import torch.nn.functional as F

from sglang.srt.layers.moe.hot_expert_pool import (
    LayerHotPool,
    _get_dev_state,
    forward_gpu_all_resident_fp8,
)

LIB_PATH = "/h/sglang-qsa/python/sglang/srt/layers/moe/_mp31_mxfp4_moe.so"


def load_mxfp4_lib():
    lib = ctypes.CDLL(LIB_PATH)
    fn = lib.mp31_mxfp4_moe_forward
    fn.argtypes = [
        ctypes.c_void_p,  # x_bf16
        ctypes.c_void_p,  # w13_u8
        ctypes.c_void_p,  # s13_u8
        ctypes.c_void_p,  # w2_u8
        ctypes.c_void_p,  # s2_u8
        ctypes.c_void_p,  # slots (int32)
        ctypes.c_void_p,  # wts_flat (f32)
        ctypes.c_void_p,  # act_buf (f32)
        ctypes.c_void_p,  # out_f32 (f32)
        ctypes.c_int,     # T
        ctypes.c_int,     # P
        ctypes.c_int,     # H
        ctypes.c_int,     # I
        ctypes.c_int,     # K
        ctypes.c_float,   # swiglu_limit
        ctypes.c_void_p,  # stream
    ]
    fn.restype = ctypes.c_int
    return fn


def _dequant_mxfp4_ref(w_u8, s_u8):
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


def main():
    fn = load_mxfp4_lib()
    dev = torch.device("musa:0")
    E, H, I = 32, 5120, 2304
    torch.manual_seed(7)

    w13_cpu = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8)
    w2_cpu = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8)
    s13_cpu = torch.randint(120, 126, (E, 2 * I, H // 32), dtype=torch.uint8)
    s2_cpu = torch.randint(120, 126, (E, H, I // 32), dtype=torch.uint8)

    # Native MXFP4 GPU buffers (half the VRAM of FP8!)
    m0 = torch.musa.memory_allocated()
    w13_gpu = w13_cpu.to(dev).contiguous()
    w2_gpu = w2_cpu.to(dev).contiguous()
    s13_gpu = s13_cpu.to(dev).contiguous()
    s2_gpu = s2_cpu.to(dev).contiguous()
    m1 = torch.musa.memory_allocated()
    print(f"[MXFP4 VRAM] E={E}: {(m1 - m0)/1024**2:.1f} MiB ({(m1 - m0)/1024**2/E:.2f} MiB/expert)", flush=True)

    # FP8 Triton pool for A/B speed comparison
    pool_fp8 = LayerHotPool(
        layer_id=0, num_experts=E, num_slots=E, seed_experts=list(range(E)),
        H=H, I=I, device=dev, w13_cpu=w13_cpu, w2_cpu=w2_cpu,
        s13_u8_cpu=s13_cpu, s2_u8_cpu=s2_cpu, window=0, static=True,
    )
    _get_dev_state(dev, H, I, max_p=192, max_t=32)

    act_buf = torch.empty((192, I), device=dev, dtype=torch.float32)
    out_f32 = torch.empty((32, H), device=dev, dtype=torch.float32)

    def run_mxfp4(x, slots, wts, K, lim=10.0):
        T = x.shape[0]
        P = T * K
        out_s = out_f32[:T]
        out_s.zero_()
        stream = torch.musa.current_stream(dev).musa_stream
        rc = fn(
            x.data_ptr(), w13_gpu.data_ptr(), s13_gpu.data_ptr(),
            w2_gpu.data_ptr(), s2_gpu.data_ptr(),
            slots.data_ptr(), wts.data_ptr(),
            act_buf.data_ptr(), out_s.data_ptr(),
            T, P, H, I, K, float(lim), stream,
        )
        assert rc == 0, f"mp31_mxfp4_moe_forward rc={rc}"
        return out_s

    for T, K in ((1, 3), (1, 6), (4, 3), (4, 6), (6, 6)):
        x1 = torch.randn(T, H, device=dev, dtype=torch.bfloat16) * 0.25
        ids1 = torch.randint(0, E, (T, K), device=dev, dtype=torch.int32)
        if T == 1 and K == 6:
            ids1[0, 5] = -1  # test skip=-1 path
        wts1 = torch.softmax(torch.randn(T, K, device=dev, dtype=torch.float32), dim=-1)

        y1 = run_mxfp4(x1, ids1.reshape(-1), wts1.reshape(-1), K).clone()
        torch.musa.synchronize()
        ref1 = _cpu_ref_moe(x1, ids1, wts1, w13_cpu, s13_cpu, w2_cpu, s2_cpu)
        cos1 = F.cosine_similarity(y1.cpu().float().flatten(), ref1.flatten(), dim=0).item()

        # Second input write-verify
        x2 = torch.randn(T, H, device=dev, dtype=torch.bfloat16) * 0.25
        ids2 = torch.randint(0, E, (T, K), device=dev, dtype=torch.int32)
        wts2 = torch.softmax(torch.randn(T, K, device=dev, dtype=torch.float32), dim=-1)
        y2 = run_mxfp4(x2, ids2.reshape(-1), wts2.reshape(-1), K).clone()
        torch.musa.synchronize()
        ref2 = _cpu_ref_moe(x2, ids2, wts2, w13_cpu, s13_cpu, w2_cpu, s2_cpu)
        cos2 = F.cosine_similarity(y2.cpu().float().flatten(), ref2.flatten(), dim=0).item()
        diff12 = (y1.cpu() - y2.cpu()).abs().max().item()
        assert cos1 > 0.9999 and cos2 > 0.9999 and diff12 > 1e-2, f"parity fail {cos1} {cos2} {diff12}"

        # Benchmark MXFP4 native vs FP8 Triton
        ids_b = torch.randint(0, E, (T, K), device=dev, dtype=torch.int32)
        ids_flat = ids_b.reshape(-1).contiguous()
        wts_flat = wts2.reshape(-1).contiguous()
        for _ in range(5):
            run_mxfp4(x2, ids_flat, wts_flat, K)
        torch.musa.synchronize()
        iters = 50
        t0 = time.perf_counter()
        for _ in range(iters):
            run_mxfp4(x2, ids_flat, wts_flat, K)
        torch.musa.synchronize()
        ms_mx4 = (time.perf_counter() - t0) * 1000.0 / iters

        for _ in range(5):
            forward_gpu_all_resident_fp8(pool_fp8, x2, ids_b, wts2, swiglu_limit=10.0)
        torch.musa.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            forward_gpu_all_resident_fp8(pool_fp8, x2, ids_b, wts2, swiglu_limit=10.0)
        torch.musa.synchronize()
        ms_fp8 = (time.perf_counter() - t0) * 1000.0 / iters

        bw_mx4 = (T * K * 17.93e-3) / (ms_mx4 * 1e-3)
        print(
            f"[T={T} K={K}] cos1={cos1:.6f} cos2={cos2:.6f} | "
            f"MXFP4_mu={ms_mx4:.3f} ms ({ms_mx4*40:4.1f} ms/40L, {bw_mx4:5.0f} GB/s) vs "
            f"FP8_triton={ms_fp8:.3f} ms ({ms_fp8*40:4.1f} ms/40L) | "
            f"speedup={ms_fp8/ms_mx4:.2f}x",
            flush=True,
        )

    # MUSA Graph capture + two-input replay for T=1, K=3
    T, K = 1, 3
    gx = torch.randn(T, H, device=dev, dtype=torch.bfloat16) * 0.25
    gids = torch.randint(0, E, (T, K), device=dev, dtype=torch.int32)
    gwts = torch.softmax(torch.randn(T, K, device=dev, dtype=torch.float32), dim=-1)
    run_mxfp4(gx, gids.reshape(-1), gwts.reshape(-1), K)
    torch.musa.synchronize()
    g = torch.musa.MUSAGraph()
    with torch.musa.graph(g):
        run_mxfp4(gx, gids.reshape(-1), gwts.reshape(-1), K)
    torch.musa.synchronize()
    g.replay()
    torch.musa.synchronize()
    ga = out_f32[:T].clone()
    ref_a = _cpu_ref_moe(gx, gids, gwts, w13_cpu, s13_cpu, w2_cpu, s2_cpu)
    cos_a = F.cosine_similarity(ga.cpu().flatten(), ref_a.flatten(), dim=0).item()

    gx.copy_(torch.randn(T, H, device=dev, dtype=torch.bfloat16) * 0.25)
    gids.copy_(torch.randint(0, E, (T, K), device=dev, dtype=torch.int32))
    g.replay()
    torch.musa.synchronize()
    gb = out_f32[:T].clone()
    ref_b = _cpu_ref_moe(gx, gids, gwts, w13_cpu, s13_cpu, w2_cpu, s2_cpu)
    cos_b = F.cosine_similarity(gb.cpu().flatten(), ref_b.flatten(), dim=0).item()
    assert cos_a > 0.9999 and cos_b > 0.9999 and (ga - gb).abs().max().item() > 1e-2
    print(f"[MUSA Graph T=1 K=3] cos_a={cos_a:.6f} cos_b={cos_b:.6f} PASS", flush=True)
    print("ALL PASS", flush=True)


if __name__ == "__main__":
    main()
