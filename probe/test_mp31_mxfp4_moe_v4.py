#!/usr/bin/env python3
"""Offline verification & MUSA Graph benchmark for libmp31_mxfp4_moe_v4.so vs libqfnmx_moe.so."""
import ctypes
import sys
import torch
import torch.nn.functional as F

FP4_E2M1 = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def dequant_row_mxfp4(w_u8: torch.Tensor, s_u8: torch.Tensor) -> torch.Tensor:
    # w_u8: [N, K/2], s_u8: [N, K/32]
    N, kh = w_u8.shape
    w_cpu = w_u8.cpu()
    lo = FP4_E2M1[(w_cpu & 0xF).long()]
    hi = FP4_E2M1[((w_cpu >> 4) & 0xF).long()]
    vals = torch.stack([lo, hi], dim=-1).view(N, kh * 2)
    sc = torch.exp2(s_u8.cpu().to(torch.int32) - 127).to(torch.float32)
    return (vals.view(N, (kh * 2) // 32, 32) * sc.unsqueeze(-1)).view(N, kh * 2)


def ref_moe_mxfp4(x: torch.Tensor, w13: torch.Tensor, s13: torch.Tensor, w2: torch.Tensor, s2: torch.Tensor, ids: torch.Tensor, wts: torch.Tensor, I: int) -> torch.Tensor:
    M, H = x.shape
    topk = ids.shape[1]
    x_c = x.float().cpu()
    ids_c = ids.long().cpu()
    wts_c = wts.float().cpu()
    out = torch.zeros((M, H), dtype=torch.float32)
    cache13, cache2 = {}, {}
    for t in range(M):
        for j in range(topk):
            e = int(ids_c[t, j].item())
            if e not in cache13:
                cache13[e] = dequant_row_mxfp4(w13[e], s13[e])
                cache2[e] = dequant_row_mxfp4(w2[e], s2[e])
            gu = x_c[t] @ cache13[e].T
            g, u = gu[:I], gu[I:]
            act = F.silu(g) * u
            out[t] += wts_c[t, j] * (act @ cache2[e].T)
    return out


def bench_graph48(fn, steps: int = 48, max_wall_s: float = 2.0):
    for _ in range(2):
        fn()
    torch.musa.synchronize()
    g = torch.musa.MUSAGraph()
    with torch.musa.graph(g):
        for _ in range(steps):
            fn()
    torch.musa.synchronize()
    e0 = torch.musa.Event(enable_timing=True)
    e1 = torch.musa.Event(enable_timing=True)
    for _ in range(2):
        g.replay()
    torch.musa.synchronize()
    e0.record()
    for _ in range(5):
        g.replay()
    e1.record()
    torch.musa.synchronize()
    p_s = (e0.elapsed_time(e1) * 1e-3) / 5.0
    n_rep = max(10, min(100, int(max_wall_s / max(p_s, 1e-6))))
    e0.record()
    for _ in range(n_rep):
        g.replay()
    e1.record()
    torch.musa.synchronize()
    total_ms = e0.elapsed_time(e1) / n_rep
    return (total_ms * 1000.0) / steps, total_ms


def main():
    torch.musa.set_device(0)
    dev = "musa:0"
    lib_v4 = ctypes.CDLL("/h/musa52_so/libmp31_mxfp4_moe_v4.so")
    U, I32 = ctypes.c_uint64, ctypes.c_int32
    lib_v4.mp31_mxfp4_moe_v4_forward.restype = I32
    lib_v4.mp31_mxfp4_moe_v4_forward.argtypes = [U] * 10 + [I32] * 6

    lib_old = ctypes.CDLL("/h/musa52_so/libqfnmx_moe.so")
    lib_old.qfnmx_moe_gu_run.restype = I32
    lib_old.qfnmx_moe_gu_run.argtypes = [U] * 7 + [I32] * 3
    lib_old.qfnmx_moe_dn_run.restype = I32
    lib_old.qfnmx_moe_dn_run.argtypes = [U] * 7 + [I32] * 4

    H, E, topk = 2560, 512, 10
    all_ok = True
    print("=== MXFP4 MoE v4 Verification ===")
    for I in (320, 640, 160):
        gen = torch.Generator(device="cpu").manual_seed(123 + I)
        w13 = torch.randint(0, 256, (E, 2 * I, H // 2), generator=gen, dtype=torch.uint8).to(dev)
        s13 = torch.randint(122, 130, (E, 2 * I, H // 32), generator=gen, dtype=torch.uint8).to(dev)
        w2 = torch.randint(0, 256, (E, H, I // 2), generator=gen, dtype=torch.uint8).to(dev)
        s2 = torch.randint(122, 130, (E, H, I // 32), generator=gen, dtype=torch.uint8).to(dev)
        act_buf = torch.empty(8 * topk * I, dtype=torch.float32, device=dev)

        for M in (1, 2, 4, 8):
            x_a = (torch.randn(M, H, generator=gen) * 0.4).to(torch.bfloat16).to(dev)
            x_b = (torch.randn(M, H, generator=gen) * 0.5 + 0.25).to(torch.bfloat16).to(dev)
            ids_64 = torch.stack([torch.randperm(E, generator=gen)[:topk] for _ in range(M)]).to(dev)
            ids_32 = ids_64.to(torch.int32)
            wts_f32 = torch.softmax(torch.randn(M, topk, generator=gen), dim=-1).to(dev)
            wts_bf16 = wts_f32.to(torch.bfloat16)

            for ids_i64 in (0, 1):
                for wts_bf in (0, 1):
                    ids_t = ids_64 if ids_i64 else ids_32
                    wts_t = wts_bf16 if wts_bf else wts_f32
                    out_a = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
                    out_a2 = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
                    out_b = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
                    st = torch.musa.current_stream().musa_stream
                    rc = lib_v4.mp31_mxfp4_moe_v4_forward(
                        st, x_a.data_ptr(), w13.data_ptr(), s13.data_ptr(), w2.data_ptr(), s2.data_ptr(),
                        ids_t.data_ptr(), wts_t.data_ptr(), act_buf.data_ptr(), out_a.data_ptr(),
                        M, H, I, topk, ids_i64, wts_bf,
                    )
                    rc |= lib_v4.mp31_mxfp4_moe_v4_forward(
                        st, x_a.data_ptr(), w13.data_ptr(), s13.data_ptr(), w2.data_ptr(), s2.data_ptr(),
                        ids_t.data_ptr(), wts_t.data_ptr(), act_buf.data_ptr(), out_a2.data_ptr(),
                        M, H, I, topk, ids_i64, wts_bf,
                    )
                    rc |= lib_v4.mp31_mxfp4_moe_v4_forward(
                        st, x_b.data_ptr(), w13.data_ptr(), s13.data_ptr(), w2.data_ptr(), s2.data_ptr(),
                        ids_t.data_ptr(), wts_t.data_ptr(), act_buf.data_ptr(), out_b.data_ptr(),
                        M, H, I, topk, ids_i64, wts_bf,
                    )
                    torch.musa.synchronize()
                    assert rc == 0, f"rc={rc}"
                    c1 = float((out_a.float() - out_a2.float()).abs().max().item())

                    if (ids_i64, wts_bf) in ((0, 0), (1, 1)) and (I == 320 or M in (1, 8)):
                        ref_a = ref_moe_mxfp4(x_a, w13, s13, w2, s2, ids_t, wts_t, I)
                        ref_b = ref_moe_mxfp4(x_b, w13, s13, w2, s2, ids_t, wts_t, I)
                        rel_a = float(((out_a.float().cpu() - ref_a).abs().max() / ref_a.abs().max().clamp(min=1e-6)).item())
                        rel_b = float(((out_b.float().cpu() - ref_b).abs().max() / ref_b.abs().max().clamp(min=1e-6)).item())
                        thresh = 0.03 * torch.maximum(ref_a.abs(), ref_b.abs()) + 0.1
                        mask = (ref_a - ref_b).abs() > thresh
                        chg = int(((out_a.float().cpu() - out_b.float().cpu()).abs()[mask] > 0.05).sum().item())
                        exp_ch = int(mask.sum().item())
                        ok = (c1 == 0.0) and (max(rel_a, rel_b) < 2e-2) and (chg == exp_ch)
                        all_ok &= ok
                        print(
                            f"  I={I:3d} M={M} i64={ids_i64} wbf={wts_bf} | "
                            f"C1={c1:.1e} rel={max(rel_a, rel_b):.3e} chg={chg}/{exp_ch} -> {'PASS' if ok else 'FAIL'}",
                            flush=True,
                        )
                    else:
                        ok = (c1 == 0.0)
                        all_ok &= ok

    print("\n=== MUSA Graph 48-layer Benchmark (v4 vs old libqfnmx_moe) ===")
    print(f"{'I':>4s} {'M':>2s} | {'old_us':>8s} {'old_48ms':>9s} | {'v4_us':>8s} {'v4_48ms':>9s} | {'speedup':>7s} {'BW(GB/s)':>9s}")
    for I in (320, 640, 160):
        gen = torch.Generator(device="cpu").manual_seed(999 + I)
        w13 = torch.randint(0, 256, (E, 2 * I, H // 2), generator=gen, dtype=torch.uint8).to(dev)
        s13 = torch.randint(122, 130, (E, 2 * I, H // 32), generator=gen, dtype=torch.uint8).to(dev)
        w2 = torch.randint(0, 256, (E, H, I // 2), generator=gen, dtype=torch.uint8).to(dev)
        s2 = torch.randint(122, 130, (E, H, I // 32), generator=gen, dtype=torch.uint8).to(dev)
        act_buf = torch.empty(8 * topk * I, dtype=torch.float32, device=dev)

        for M in (1, 2, 4, 8):
            x = torch.randn(M, H, dtype=torch.bfloat16, device=dev)
            ids_f = torch.stack([torch.randperm(E)[:topk] for _ in range(M)]).to(torch.int32).to(dev).reshape(-1)
            tok = torch.arange(M, dtype=torch.int32, device=dev).repeat_interleave(topk)
            wts = torch.full((M * topk,), 0.1, dtype=torch.float32, device=dev)
            out_f32 = torch.zeros((M, H), dtype=torch.float32, device=dev)
            out_old = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
            out_v4 = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
            nslots = M * topk

            def run_old():
                st = torch.musa.current_stream().musa_stream
                r = lib_old.qfnmx_moe_gu_run(st, x.data_ptr(), w13.data_ptr(), s13.data_ptr(), ids_f.data_ptr(), tok.data_ptr(), act_buf.data_ptr(), H, 2 * I, nslots)
                r |= lib_old.qfnmx_moe_dn_run(st, act_buf.data_ptr(), w2.data_ptr(), s2.data_ptr(), ids_f.data_ptr(), wts.data_ptr(), out_f32.data_ptr(), I, H, topk, M)
                assert r == 0
                out_old.copy_(out_f32)

            def run_v4():
                st = torch.musa.current_stream().musa_stream
                r = lib_v4.mp31_mxfp4_moe_v4_forward(
                    st, x.data_ptr(), w13.data_ptr(), s13.data_ptr(), w2.data_ptr(), s2.data_ptr(),
                    ids_f.data_ptr(), wts.data_ptr(), act_buf.data_ptr(), out_v4.data_ptr(),
                    M, H, I, topk, 0, 0,
                )
                assert r == 0

            old_us, old_48 = bench_graph48(run_old)
            v4_us, v4_48 = bench_graph48(run_v4)
            # Active expert weight bytes per call (unique experts upper bound ~ nslots):
            bytes_per_slot = (2 * I * H // 2) + (2 * I * H // 32) + (H * I // 2) + (H * I // 32)
            total_bytes = nslots * bytes_per_slot
            bw = (total_bytes / 1e9) / (v4_us * 1e-6)
            print(f"{I:4d} {M:2d} | {old_us:8.2f} {old_48:9.2f} | {v4_us:8.2f} {v4_48:9.2f} | {old_us/v4_us:6.2f}x {bw:9.1f}", flush=True)

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
