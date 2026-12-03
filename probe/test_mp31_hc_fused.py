#!/usr/bin/env python3
"""Offline correctness, determinism (C1), dual-input MUSA Graph, and speed test for libmp31_hc_fused.so."""
import ctypes
import os
import sys
import torch
import torch.nn.functional as F

SO_PATH = os.environ.get("MP31_HC_SO", "/h/musa52_so/libmp31_hc_fused.so")
OLD_HC_SO = "/h/musa52_so/libqfnmx_hc.so"


def torch_mix_ref(x_norm, w_down, w_up, hc, hs, fp32=False):
    if fp32:
        xf = x_norm.float()
        wd = w_down.float()
        wu = w_up.float()
        h = F.silu(F.linear(xf, wd) / hc)
        w = torch.sigmoid(F.linear(h, wu)).view(xf.shape[0], hc, hs)
        return (w * xf.view(xf.shape[0], hc, hs)).mean(dim=-2).to(torch.bfloat16)
    h = F.silu(F.linear(x_norm, w_down) / hc)
    w = torch.sigmoid(F.linear(h, w_up)).view(x_norm.shape[0], hc, hs)
    return (w * x_norm.view(x_norm.shape[0], hc, hs)).mean(dim=-2)


def torch_combine_ref(x_norm, w_inj, res, bo, hc, hs, fp32=False):
    if fp32:
        g = 2.0 * torch.sigmoid(F.linear(x_norm.float(), w_inj.float()) / hc)
        out = res.float().view(x_norm.shape[0], hc, hs) + bo.float().unsqueeze(-2) * g.unsqueeze(-1)
        return out.flatten(-2).to(torch.bfloat16)
    g = 2.0 * torch.sigmoid(F.linear(x_norm, w_inj) / hc)
    out = res.view(x_norm.shape[0], hc, hs) + bo.unsqueeze(-2) * g.unsqueeze(-1)
    return out.flatten(-2)


def main():
    assert torch.musa.is_available(), "MUSA not available"
    dev = torch.device("musa:0")
    torch.musa.set_device(dev)

    lib = ctypes.CDLL(SO_PATH)
    U, I = ctypes.c_uint64, ctypes.c_int32
    lib.mp31_hc_down_silu_run.restype = I
    lib.mp31_hc_down_silu_run.argtypes = [U, U, U, U, I, I, I, I]
    lib.mp31_hc_up_sigmoid_mix_run.restype = I
    lib.mp31_hc_up_sigmoid_mix_run.argtypes = [U, U, U, U, U, I, I, I, I]
    lib.mp31_hc_mix_fused_run.restype = I
    lib.mp31_hc_mix_fused_run.argtypes = [U, U, U, U, U, U, I, I, I, I]
    lib.mp31_hc_inject_combine_run.restype = I
    lib.mp31_hc_inject_combine_run.argtypes = [U, U, U, U, U, U, I, I, I]

    old_lib = None
    if os.path.exists(OLD_HC_SO):
        old_lib = ctypes.CDLL(OLD_HC_SO)
        old_lib.qfnmx_hc_inject_gate_run.restype = I
        old_lib.qfnmx_hc_inject_gate_run.argtypes = [U] * 5 + [I, I]

    hs, hc, L = 2560, 4, 320
    K = hc * hs
    torch.manual_seed(42)
    w_down = (torch.randn(L, K, device=dev, dtype=torch.float32) * 0.04).to(torch.bfloat16).contiguous()
    w_up = (torch.randn(K, L, device=dev, dtype=torch.float32) * 0.04).to(torch.bfloat16).contiguous()
    w_inj = (torch.randn(hc, K, device=dev, dtype=torch.float32) * 0.04).to(torch.bfloat16).contiguous()

    h_buf = torch.empty(8 * L, device=dev, dtype=torch.float32)
    stream_ptr = lambda: int(torch.musa.current_stream().musa_stream)

    print("=== 1. ACCURACY, DETERMINISM (C1=0.0) & DUAL-INPUT MUSA GRAPH ===")
    all_ok = True
    for M in (1, 2, 4, 5, 8):
        x1 = (torch.randn(M, K, device=dev, dtype=torch.float32) * 0.8).to(torch.bfloat16).contiguous()
        x2 = (torch.randn(M, K, device=dev, dtype=torch.float32) * 0.8 + 0.3).to(torch.bfloat16).contiguous()
        res1 = (torch.randn(M, K, device=dev, dtype=torch.float32) * 0.8).to(torch.bfloat16).contiguous()
        res2 = (torch.randn(M, K, device=dev, dtype=torch.float32) * 0.8 - 0.25).to(torch.bfloat16).contiguous()
        bo1 = (torch.randn(M, hs, device=dev, dtype=torch.float32) * 0.5).to(torch.bfloat16).contiguous()
        bo2 = (torch.randn(M, hs, device=dev, dtype=torch.float32) * 0.5 + 0.2).to(torch.bfloat16).contiguous()

        # --- MIX ---
        out_mix_a = torch.empty((M, hs), device=dev, dtype=torch.bfloat16)
        out_mix_b = torch.empty((M, hs), device=dev, dtype=torch.bfloat16)
        rc = lib.mp31_hc_mix_fused_run(stream_ptr(), x1.data_ptr(), w_down.data_ptr(), w_up.data_ptr(),
                                       h_buf.data_ptr(), out_mix_a.data_ptr(), M, hs, L, hc)
        assert rc == 0, "rc=%d" % rc
        rc = lib.mp31_hc_mix_fused_run(stream_ptr(), x1.data_ptr(), w_down.data_ptr(), w_up.data_ptr(),
                                       h_buf.data_ptr(), out_mix_b.data_ptr(), M, hs, L, hc)
        assert rc == 0
        torch.musa.synchronize()
        c1_mix = float((out_mix_a - out_mix_b).abs().max().item())
        ref32_mix = torch_mix_ref(x1, w_down, w_up, hc, hs, fp32=True)
        refbf_mix = torch_mix_ref(x1, w_down, w_up, hc, hs, fp32=False)
        rel_f32_mix = float((out_mix_a.float() - ref32_mix.float()).norm() / ref32_mix.float().norm().clamp(min=1e-6))
        rel_bf_mix = float((out_mix_a.float() - refbf_mix.float()).norm() / refbf_mix.float().norm().clamp(min=1e-6))

        # --- COMBINE ---
        out_cmb_a = torch.empty((M, K), device=dev, dtype=torch.bfloat16)
        out_cmb_b = torch.empty((M, K), device=dev, dtype=torch.bfloat16)
        rc = lib.mp31_hc_inject_combine_run(stream_ptr(), x1.data_ptr(), w_inj.data_ptr(), res1.data_ptr(),
                                            bo1.data_ptr(), out_cmb_a.data_ptr(), M, hs, hc)
        assert rc == 0, "rc=%d" % rc
        rc = lib.mp31_hc_inject_combine_run(stream_ptr(), x1.data_ptr(), w_inj.data_ptr(), res1.data_ptr(),
                                            bo1.data_ptr(), out_cmb_b.data_ptr(), M, hs, hc)
        assert rc == 0
        torch.musa.synchronize()
        c1_cmb = float((out_cmb_a - out_cmb_b).abs().max().item())
        ref32_cmb = torch_combine_ref(x1, w_inj, res1, bo1, hc, hs, fp32=True)
        refbf_cmb = torch_combine_ref(x1, w_inj, res1, bo1, hc, hs, fp32=False)
        rel_f32_cmb = float((out_cmb_a.float() - ref32_cmb.float()).norm() / ref32_cmb.float().norm().clamp(min=1e-6))
        rel_bf_cmb = float((out_cmb_a.float() - refbf_cmb.float()).norm() / refbf_cmb.float().norm().clamp(min=1e-6))

        # --- DUAL-INPUT GRAPH CHECK ---
        g_x = x1.clone()
        g_res = res1.clone()
        g_bo = bo1.clone()
        g_mix = torch.empty((M, hs), device=dev, dtype=torch.bfloat16)
        g_cmb = torch.empty((M, K), device=dev, dtype=torch.bfloat16)
        # Warmup
        lib.mp31_hc_mix_fused_run(stream_ptr(), g_x.data_ptr(), w_down.data_ptr(), w_up.data_ptr(),
                                  h_buf.data_ptr(), g_mix.data_ptr(), M, hs, L, hc)
        lib.mp31_hc_inject_combine_run(stream_ptr(), g_x.data_ptr(), w_inj.data_ptr(), g_res.data_ptr(),
                                       g_bo.data_ptr(), g_cmb.data_ptr(), M, hs, hc)
        torch.musa.synchronize()

        mg = torch.musa.MUSAGraph()
        with torch.musa.graph(mg):
            lib.mp31_hc_mix_fused_run(stream_ptr(), g_x.data_ptr(), w_down.data_ptr(), w_up.data_ptr(),
                                      h_buf.data_ptr(), g_mix.data_ptr(), M, hs, L, hc)
            lib.mp31_hc_inject_combine_run(stream_ptr(), g_x.data_ptr(), w_inj.data_ptr(), g_res.data_ptr(),
                                           g_bo.data_ptr(), g_cmb.data_ptr(), M, hs, hc)
        mg.replay()
        torch.musa.synchronize()
        m1 = g_mix.clone()
        c1g = g_cmb.clone()

        g_x.copy_(x2)
        g_res.copy_(res2)
        g_bo.copy_(bo2)
        mg.replay()
        torch.musa.synchronize()
        m2 = g_mix.clone()
        c2g = g_cmb.clone()

        ref_m2 = torch_mix_ref(x2, w_down, w_up, hc, hs, fp32=True)
        ref_c2 = torch_combine_ref(x2, w_inj, res2, bo2, hc, hs, fp32=True)
        rel_m2 = float((m2.float() - ref_m2.float()).norm() / ref_m2.float().norm().clamp(min=1e-6))
        rel_c2 = float((c2g.float() - ref_c2.float()).norm() / ref_c2.float().norm().clamp(min=1e-6))
        chg_mix = float(((m1 - m2).abs() > 1e-2).float().mean().item() * 100.0)
        chg_cmb = float(((c1g - c2g).abs() > 1e-2).float().mean().item() * 100.0)

        ok = (
            c1_mix == 0.0 and c1_cmb == 0.0 and
            rel_f32_mix < 5e-3 and rel_bf_mix < 5e-3 and
            rel_f32_cmb < 5e-3 and rel_bf_cmb < 5e-3 and
            rel_m2 < 5e-3 and rel_c2 < 5e-3 and
            chg_mix > 90.0 and chg_cmb > 90.0
        )
        all_ok = all_ok and ok
        print("  M=%d MIX(c1=%.1f rel32=%.2e relbf=%.2e g2=%.2e chg=%.1f%%) CMB(c1=%.1f rel32=%.2e relbf=%.2e g2=%.2e chg=%.1f%%) %s" % (
            M, c1_mix, rel_f32_mix, rel_bf_mix, rel_m2, chg_mix,
            c1_cmb, rel_f32_cmb, rel_bf_cmb, rel_c2, chg_cmb,
            "PASS" if ok else "FAIL"
        ))

    print("\n=== 2. MUSA GRAPH BENCHMARK (97-step READ / 96-step WRITE) ===")
    # Also try importing _qfnmx_hc_combine_impl / _qfnmx_hc_mix_tail_impl if sglang is in PYTHONPATH
    try:
        from sglang.srt.layers.hyperconnection import _qfnmx_hc_combine_impl, _qfnmx_hc_mix_tail_impl
        have_triton_hc = True
    except Exception as e:
        print("  note: no triton hc import (%s), using pure torch ref" % e)
        have_triton_hc = False

    def bench_graph(steps, fn, warmup=5, iters=30):
        fn()
        torch.musa.synchronize()
        g = torch.musa.MUSAGraph()
        with torch.musa.graph(g):
            for _ in range(steps):
                fn()
        for _ in range(warmup):
            g.replay()
        torch.musa.synchronize()
        ev0 = torch.musa.Event(enable_timing=True)
        ev1 = torch.musa.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            g.replay()
        ev1.record()
        torch.musa.synchronize()
        total_ms = ev0.elapsed_time(ev1) / iters
        return total_ms, (total_ms * 1000.0) / steps

    for M in (1, 2, 4, 5, 8):
        x = (torch.randn(M, K, device=dev, dtype=torch.float32) * 0.5).to(torch.bfloat16).contiguous()
        res = (torch.randn(M, K, device=dev, dtype=torch.float32) * 0.5).to(torch.bfloat16).contiguous()
        bo = (torch.randn(M, hs, device=dev, dtype=torch.float32) * 0.5).to(torch.bfloat16).contiguous()
        out_mix = torch.empty((M, hs), device=dev, dtype=torch.bfloat16)
        out_cmb = torch.empty((M, K), device=dev, dtype=torch.bfloat16)
        old_out = torch.empty(4, device=dev, dtype=torch.float32)
        old_gate = torch.empty(4, device=dev, dtype=torch.float32)

        def base_read():
            h = F.silu(F.linear(x, w_down) / hc)
            w = torch.sigmoid(F.linear(h, w_up))
            if have_triton_hc:
                return _qfnmx_hc_mix_tail_impl(w, x, hc, hs)
            return (w.view(M, hc, hs) * x.view(M, hc, hs)).mean(dim=-2)

        def fused_read():
            lib.mp31_hc_mix_fused_run(stream_ptr(), x.data_ptr(), w_down.data_ptr(), w_up.data_ptr(),
                                      h_buf.data_ptr(), out_mix.data_ptr(), M, hs, L, hc)

        def base_write_torch():
            g = 2.0 * torch.sigmoid(F.linear(x, w_inj) / hc)
            if have_triton_hc:
                return _qfnmx_hc_combine_impl(res, bo, g, hc, hs)
            return (res.view(M, hc, hs) + bo.unsqueeze(-2) * g.unsqueeze(-1)).flatten(-2)

        def base_write():
            if M == 1 and old_lib is not None:
                old_lib.qfnmx_hc_inject_gate_run(stream_ptr(), x.data_ptr(), w_inj.data_ptr(),
                                                 old_out.data_ptr(), old_gate.data_ptr(), K, hc)
                g = old_gate.view(1, 4)
                if have_triton_hc:
                    return _qfnmx_hc_combine_impl(res, bo, g, hc, hs)
                return (res.view(M, hc, hs) + bo.unsqueeze(-2) * g.unsqueeze(-1)).flatten(-2)
            return base_write_torch()

        def fused_write():
            lib.mp31_hc_inject_combine_run(stream_ptr(), x.data_ptr(), w_inj.data_ptr(), res.data_ptr(),
                                           bo.data_ptr(), out_cmb.data_ptr(), M, hs, hc)

        br_ms, br_us = bench_graph(97, base_read)
        fr_ms, fr_us = bench_graph(97, fused_read)
        bwt_ms, bwt_us = bench_graph(96, base_write_torch)
        bw_ms, bw_us = bench_graph(96, base_write)
        fw_ms, fw_us = bench_graph(96, fused_write)

        print("  M=%d READ : base=%.2fms (%.2fus) -> fused=%.2fms (%.2fus)  speedup=%.2fx" % (
            M, br_ms, br_us, fr_ms, fr_us, br_us / fr_us
        ))
        print("  M=%d WRITE: torch=%.2fms (%.2fus) old=%.2fms (%.2fus) -> fused=%.2fms (%.2fus)  vs_torch=%.2fx vs_old=%.2fx" % (
            M, bwt_ms, bwt_us, bw_ms, bw_us, fw_ms, fw_us, bwt_us / fw_us, bw_us / fw_us
        ))
        if M == 1:
            assert (br_us / fr_us) >= 2.0 and fr_us <= 18.0, "M=1 read gate failed: %.2fus %.2fx" % (fr_us, br_us / fr_us)
            assert (bw_us / fw_us) >= 1.4 and fw_us <= 7.5 and (bwt_us / fw_us) >= 2.0, "M=1 write gate failed: %.2fus" % fw_us

    assert all_ok, "accuracy check failed"
    print("\nALL MP31_HC_FUSED CHECKS PASSED!")


if __name__ == "__main__":
    main()
