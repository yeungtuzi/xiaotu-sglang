#!/usr/bin/env python3
"""Offline verification & MUSA Graph benchmark for libmp31_fp8_gemv.so vs Triton w8a8_block_fp8_linear."""
import ctypes
import sys
import time
import torch

sys.path.insert(0, "/h/sgl-musa-0516/python")
from sglang.srt.layers.quantization.fp8_utils import triton_w8a8_block_fp8_linear


def dequant_ref(x: torch.Tensor, w_fp8: torch.Tensor, w_scale: torch.Tensor, bias=None) -> torch.Tensor:
    N, K = w_fp8.shape
    wf = w_fp8.cpu().float()
    pad_n = (128 - (N % 128)) % 128
    if pad_n:
        wf = torch.nn.functional.pad(wf, (0, 0, 0, pad_n))
    N_pad = wf.shape[0]
    wf = wf.view(N_pad // 128, 128, K // 128, 128)
    wf = (wf * w_scale.cpu().float()[:, None, :, None]).view(N_pad, K)[:N, :]
    out = x.cpu().float() @ wf.T
    if bias is not None:
        out = out + bias.cpu().float()
    return out


def make_inputs(M: int, N: int, K: int, device: str):
    g = torch.Generator(device="cpu").manual_seed(42 + M * 7 + N)
    x_a = (torch.randn(M, K, generator=g, dtype=torch.float32) * 0.5).to(torch.bfloat16).to(device)
    x_b = (torch.randn(M, K, generator=g, dtype=torch.float32) * 0.7 - 0.3).to(torch.bfloat16).to(device)
    w_raw = (torch.randn(N, K, generator=g, dtype=torch.float32) * 1.5).clamp(-240.0, 240.0)
    w_fp8 = w_raw.to(torch.float8_e4m3fn).to(device)
    sn = (N + 127) // 128
    sk = K // 128
    w_scale = (torch.rand(sn, sk, generator=g, dtype=torch.float32) * 0.1 + 0.01).to(device)
    bias = (torch.randn(N, generator=g, dtype=torch.float32) * 0.2).to(torch.bfloat16).to(device)
    return x_a, x_b, w_fp8, w_scale, bias


def bench_graph50(fn, steps: int = 50, max_wall_s: float = 2.0):
    for _ in range(3):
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
    return (e0.elapsed_time(e1) * 1000.0) / (n_rep * steps)


def main():
    torch.musa.set_device(0)
    dev = "musa:0"
    lib = ctypes.CDLL("/h/musa52_so/libmp31_fp8_gemv.so")
    U, I32 = ctypes.c_uint64, ctypes.c_int32
    lib.mp31_fp8_blk128_gemv.restype = I32
    lib.mp31_fp8_blk128_gemv.argtypes = [U, U, U, U, U, U, I32, I32, I32]

    shapes = [(6656, 2560), (2560, 2048), (3584, 2560), (2560, 3072)]
    all_ok = True

    print("=== FP8 [128,128] GEMV Verification ===")
    for N, K in shapes:
        for M in (1, 2, 4, 8):
            x_a, x_b, w_fp8, w_scale, bias = make_inputs(M, N, K, dev)
            out_a = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
            out_a2 = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
            out_b = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
            for use_bias in (False, True):
                bptr = bias.data_ptr() if use_bias else 0
                bten = bias if use_bias else None
                st = torch.musa.current_stream().musa_stream
                rc = lib.mp31_fp8_blk128_gemv(st, x_a.data_ptr(), w_fp8.data_ptr(), w_scale.data_ptr(), bptr, out_a.data_ptr(), M, N, K)
                rc |= lib.mp31_fp8_blk128_gemv(st, x_a.data_ptr(), w_fp8.data_ptr(), w_scale.data_ptr(), bptr, out_a2.data_ptr(), M, N, K)
                rc |= lib.mp31_fp8_blk128_gemv(st, x_b.data_ptr(), w_fp8.data_ptr(), w_scale.data_ptr(), bptr, out_b.data_ptr(), M, N, K)
                torch.musa.synchronize()
                assert rc == 0, f"rc={rc}"
                c1_diff = float((out_a.float() - out_a2.float()).abs().max().item())

                ref_a = dequant_ref(x_a, w_fp8, w_scale, bten)
                ref_b = dequant_ref(x_b, w_fp8, w_scale, bten)
                rel_a = float(((out_a.float().cpu() - ref_a).abs().max() / ref_a.abs().max().clamp(min=1e-6)).item())
                rel_b = float(((out_b.float().cpu() - ref_b).abs().max() / ref_b.abs().max().clamp(min=1e-6)).item())

                mask = (ref_a - ref_b).abs() > 0.2
                changed = int(((out_a.float().cpu() - out_b.float().cpu()).abs()[mask] > 0.05).sum().item())
                exp_ch = int(mask.sum().item())

                tri_rel = -1.0
                if M == 1 and not use_bias:
                    tri_a = triton_w8a8_block_fp8_linear(x_a, w_fp8, [128, 128], w_scale, bias=None)
                    tri_rel = float(((out_a.float() - tri_a.float()).abs().max() / tri_a.float().abs().max().clamp(min=1e-6)).item())

                ok = (rc == 0) and (c1_diff == 0.0) and (max(rel_a, rel_b) < 2e-2) and (changed == exp_ch)
                all_ok &= ok
                if not ok or use_bias or M in (1, 8):
                    print(
                        f"  shape=({N:4d},{K:4d}) M={M} bias={str(use_bias):5s} | "
                        f"C1={c1_diff:.1e} rel={max(rel_a, rel_b):.3e} tri_rel={tri_rel:.2e} "
                        f"chg={changed}/{exp_ch} -> {'PASS' if ok else 'FAIL'}",
                        flush=True,
                    )

    print("\n=== MUSA Graph 50-step Benchmark (FP8 GEMV vs Triton) ===")
    print(f"{'shape(N,K)':>14s} {'M':>2s} | {'triton_us':>10s} {'gemv_us':>10s} | {'speedup':>7s} {'BW(GB/s)':>9s}")
    for N, K in shapes:
        for M in (1, 2, 4, 8):
            x_a, _, w_fp8, w_scale, _ = make_inputs(M, N, K, dev)
            out = torch.empty((M, N), dtype=torch.bfloat16, device=dev)

            def run_gemv():
                st = torch.musa.current_stream().musa_stream
                r = lib.mp31_fp8_blk128_gemv(st, x_a.data_ptr(), w_fp8.data_ptr(), w_scale.data_ptr(), 0, out.data_ptr(), M, N, K)
                assert r == 0

            def run_tri():
                return triton_w8a8_block_fp8_linear(x_a, w_fp8, [128, 128], w_scale, bias=None)

            tri_us = bench_graph50(run_tri)
            gemv_us = bench_graph50(run_gemv)
            total_bytes = N * K + M * K * 2 + M * N * 2 + ((N + 127) // 128) * (K // 128) * 4
            bw = (total_bytes / 1e9) / (gemv_us * 1e-6)
            print(f"  ({N:4d},{K:4d}) {M:2d} | {tri_us:10.2f} {gemv_us:10.2f} | {tri_us/gemv_us:6.2f}x {bw:9.1f}", flush=True)

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
