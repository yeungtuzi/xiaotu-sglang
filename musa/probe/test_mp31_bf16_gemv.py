#!/usr/bin/env python3
"""Offline verification & MUSA Graph microbench for libmp31_bf16_gemv.so on GPU2."""
import ctypes
import os
import torch
import torch.nn.functional as F

SO_PATH = os.environ.get("MP31_BF16_SO", "/h/musa52_so/libmp31_bf16_gemv.so")


def bench_graph(steps, fn, warmup=5, iters=20):
    fn()
    torch.musa.synchronize()
    g = torch.musa.MUSAGraph()
    with torch.musa.graph(g):
        for _ in range(steps):
            fn()
    for _ in range(warmup):
        g.replay()
    torch.musa.synchronize()
    e0 = torch.musa.Event(enable_timing=True)
    e1 = torch.musa.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        g.replay()
    e1.record()
    torch.musa.synchronize()
    return e0.elapsed_time(e1) * 1000.0 / (iters * steps)


def torch_topk10_ref(logits_bf16, renorm):
    lf = logits_bf16.float()
    probs = torch.softmax(lf, dim=-1)
    # Emulate exact deterministic lowest-index tie-breaking via descending stable argsort or sequential argmax
    M = probs.shape[0]
    w_out = torch.empty((M, 10), device=probs.device, dtype=torch.float32)
    i_out = torch.empty((M, 10), device=probs.device, dtype=torch.int32)
    p = probs.clone()
    for k in range(10):
        vals, idxs = p.max(dim=-1)
        w_out[:, k] = vals
        i_out[:, k] = idxs.to(torch.int32)
        p.scatter_(1, idxs.unsqueeze(1), -1e30)
    if renorm:
        w_out = w_out / w_out.sum(dim=-1, keepdim=True)
    return w_out, i_out


def main():
    assert torch.musa.is_available()
    dev = torch.device("musa:0")
    torch.musa.set_device(dev)

    lib = ctypes.CDLL(SO_PATH)
    U, I = ctypes.c_uint64, ctypes.c_int32
    lib.mp31_bf16_gemv_run.restype = I
    lib.mp31_bf16_gemv_run.argtypes = [U, U, U, U, U, I, I, I]
    lib.mp31_bf16_gemv_swiglu_run.restype = I
    lib.mp31_bf16_gemv_swiglu_run.argtypes = [U, U, U, U, I, I, I]
    lib.mp31_topk10_softmax_512_run.restype = I
    lib.mp31_topk10_softmax_512_run.argtypes = [U, U, U, U, I, I]

    sp = lambda: int(torch.musa.current_stream().musa_stream)
    torch.manual_seed(123)

    print("=== 1. BF16 GEMV ACCURACY, C1=0.0 & DUAL-INPUT MUSA GRAPH ===")
    shapes = [(32, 2560), (512, 2560), (640, 2560), (2560, 320), (2560, 160), (124160, 2560)]
    for N, K in shapes:
        w = (torch.randn(N, K, device=dev, dtype=torch.float32) * (1.0 / (K ** 0.5))).to(torch.bfloat16).contiguous()
        bias = (torch.randn(N, device=dev, dtype=torch.float32) * 0.2).to(torch.bfloat16).contiguous()
        m_list = (1, 5, 8) if N > 10000 else (1, 2, 4, 5, 8)
        for M in m_list:
            for use_bias in (False, True):
                if N > 10000 and use_bias and M != 1:
                    continue
                x1 = (torch.randn(M, K, device=dev, dtype=torch.float32) * 0.8).to(torch.bfloat16).contiguous()
                x2 = (torch.randn(M, K, device=dev, dtype=torch.float32) * 0.8 + 0.3).to(torch.bfloat16).contiguous()
                oa = torch.empty((M, N), device=dev, dtype=torch.bfloat16)
                ob = torch.empty((M, N), device=dev, dtype=torch.bfloat16)
                bp = bias.data_ptr() if use_bias else 0
                assert lib.mp31_bf16_gemv_run(sp(), x1.data_ptr(), w.data_ptr(), bp, oa.data_ptr(), M, N, K) == 0
                assert lib.mp31_bf16_gemv_run(sp(), x1.data_ptr(), w.data_ptr(), bp, ob.data_ptr(), M, N, K) == 0
                torch.musa.synchronize()
                c1 = float((oa - ob).abs().max().item())
                ref = F.linear(x1.float(), w.float(), bias.float() if use_bias else None).to(torch.bfloat16)
                rel = float((oa.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-6))

                if M in (1, 5) and (N <= 5000 or not use_bias):
                    gx = x1.clone()
                    go = torch.empty((M, N), device=dev, dtype=torch.bfloat16)
                    lib.mp31_bf16_gemv_run(sp(), gx.data_ptr(), w.data_ptr(), bp, go.data_ptr(), M, N, K)
                    torch.musa.synchronize()
                    mg = torch.musa.MUSAGraph()
                    with torch.musa.graph(mg):
                        lib.mp31_bf16_gemv_run(sp(), gx.data_ptr(), w.data_ptr(), bp, go.data_ptr(), M, N, K)
                    mg.replay()
                    torch.musa.synchronize()
                    y1 = go.clone()
                    gx.copy_(x2)
                    mg.replay()
                    torch.musa.synchronize()
                    y2 = go.clone()
                    ref2 = F.linear(x2.float(), w.float(), bias.float() if use_bias else None).to(torch.bfloat16)
                    rel2 = float((y2.float() - ref2.float()).norm() / ref2.float().norm().clamp(min=1e-6))
                    # Adjust diff threshold proportional to matrix output scale
                    thr = max(1e-3, float(y1.float().std().item()) * 0.05)
                    chg = float(((y1 - y2).abs() > thr).float().mean().item() * 100.0)
                    assert chg > 90.0 and rel2 < 3e-3, "dual fail (%d,%d) M=%d chg=%.1f rel2=%.2e" % (N, K, M, chg, rel2)
                assert c1 == 0.0 and rel < 3e-3, "acc fail (%d,%d) M=%d bias=%s c1=%.2e rel=%.2e" % (N, K, M, use_bias, c1, rel)
        print("  GEMV (%6d, %4d) M=%s bias=F/T: c1=0.0 rel<3e-3 dual=PASS" % (N, K, m_list))

    print("\n=== 2. BF16 SWIGLU GEMV ACCURACY, C1=0.0 & DUAL-INPUT MUSA GRAPH ===")
    for I_dim, K in ((320, 2560), (160, 2560)):
        wgu = (torch.randn(2 * I_dim, K, device=dev, dtype=torch.float32) * (1.0 / (K ** 0.5))).to(torch.bfloat16).contiguous()
        for M in (1, 2, 4, 5, 8):
            x1 = (torch.randn(M, K, device=dev, dtype=torch.float32) * 0.8).to(torch.bfloat16).contiguous()
            x2 = (torch.randn(M, K, device=dev, dtype=torch.float32) * 0.8 - 0.3).to(torch.bfloat16).contiguous()
            oa = torch.empty((M, I_dim), device=dev, dtype=torch.bfloat16)
            ob = torch.empty((M, I_dim), device=dev, dtype=torch.bfloat16)
            assert lib.mp31_bf16_gemv_swiglu_run(sp(), x1.data_ptr(), wgu.data_ptr(), oa.data_ptr(), M, I_dim, K) == 0
            assert lib.mp31_bf16_gemv_swiglu_run(sp(), x1.data_ptr(), wgu.data_ptr(), ob.data_ptr(), M, I_dim, K) == 0
            torch.musa.synchronize()
            c1 = float((oa - ob).abs().max().item())
            gu_ref = F.linear(x1.float(), wgu.float())
            ref = (F.silu(gu_ref[:, :I_dim]) * gu_ref[:, I_dim:]).to(torch.bfloat16)
            rel = float((oa.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-6))

            gx = x1.clone()
            go = torch.empty((M, I_dim), device=dev, dtype=torch.bfloat16)
            lib.mp31_bf16_gemv_swiglu_run(sp(), gx.data_ptr(), wgu.data_ptr(), go.data_ptr(), M, I_dim, K)
            torch.musa.synchronize()
            mg = torch.musa.MUSAGraph()
            with torch.musa.graph(mg):
                lib.mp31_bf16_gemv_swiglu_run(sp(), gx.data_ptr(), wgu.data_ptr(), go.data_ptr(), M, I_dim, K)
            mg.replay(); torch.musa.synchronize(); y1 = go.clone()
            gx.copy_(x2); mg.replay(); torch.musa.synchronize(); y2 = go.clone()
            gu_ref2 = F.linear(x2.float(), wgu.float())
            ref2 = (F.silu(gu_ref2[:, :I_dim]) * gu_ref2[:, I_dim:]).to(torch.bfloat16)
            rel2 = float((y2.float() - ref2.float()).norm() / ref2.float().norm().clamp(min=1e-6))
            chg = float(((y1 - y2).abs() > 1e-3).float().mean().item() * 100.0)
            assert c1 == 0.0 and rel < 3e-3 and rel2 < 3e-3 and chg > 90.0
        print("  SWIGLU (I=%d, K=%d) M=1..8: c1=0.0 rel<3e-3 dual=PASS" % (I_dim, K))

    print("\n=== 3. TOPK10 SOFTMAX-512 ACCURACY + ADVERSARIAL TIES + DUAL-INPUT ===")
    for M in (1, 2, 4, 5, 8, 16):
        for renorm in (True, False):
            l1 = (torch.randn(M, 512, device=dev, dtype=torch.float32) * 3.0).to(torch.bfloat16).contiguous()
            w_out = torch.empty((M, 10), device=dev, dtype=torch.float32)
            i_out = torch.empty((M, 10), device=dev, dtype=torch.int32)
            assert lib.mp31_topk10_softmax_512_run(sp(), l1.data_ptr(), w_out.data_ptr(), i_out.data_ptr(), M, int(renorm)) == 0
            torch.musa.synchronize()
            w_ref, i_ref = torch_topk10_ref(l1, renorm)
            max_w = float((w_out - w_ref).abs().max().item())
            exact_id = bool((i_out == i_ref).all().item())
            assert exact_id and max_w < 1e-4, "topk fail M=%d renorm=%s exact=%s max_w=%.2e" % (M, renorm, exact_id, max_w)

    # Adversarial tie-break test: identical top scores & all zeros
    adv = torch.full((3, 512), -5.0, device=dev, dtype=torch.bfloat16)
    adv[0, 50:70] = 3.5   # 20-way exact tie -> expect indices 50..59
    adv[1, :] = 0.0       # 512-way exact tie -> expect indices 0..9
    adv[2, [500, 100, 300, 200, 50, 400, 10, 490, 250, 350, 150, 450]] = 4.0  # sorted ascending 10,50,100,...
    adv_w = torch.empty((3, 10), device=dev, dtype=torch.float32)
    adv_i = torch.empty((3, 10), device=dev, dtype=torch.int32)
    assert lib.mp31_topk10_softmax_512_run(sp(), adv.data_ptr(), adv_w.data_ptr(), adv_i.data_ptr(), 3, 1) == 0
    torch.musa.synchronize()
    rw, ri = torch_topk10_ref(adv, True)
    assert (adv_i == ri).all().item() and (adv_w - rw).abs().max().item() < 1e-5
    print("  TOPK10 M=1..16 renorm=T/F + adversarial ties: 100%% exact topk_ids & weights diff<1e-4 PASS")

    print("\n=== 4. MUSA GRAPH MICROBENCH (50-step; 10-step for lm_head) ===")
    gemv_m1_results = {}
    for N, K in shapes:
        steps = 10 if N > 10000 else 50
        iters = 8 if N > 10000 else 25
        w = torch.randn(N, K, device=dev, dtype=torch.bfloat16).contiguous()
        for M in (1, 2, 4, 5, 8):
            if N > 10000 and M not in (1, 5):
                continue
            x = torch.randn(M, K, device=dev, dtype=torch.bfloat16).contiguous()
            out = torch.empty((M, N), device=dev, dtype=torch.bfloat16)
            u_base = bench_graph(steps, lambda: F.linear(x, w), iters=iters)
            u_ours = bench_graph(steps, lambda: lib.mp31_bf16_gemv_run(sp(), x.data_ptr(), w.data_ptr(), 0, out.data_ptr(), M, N, K), iters=iters)
            bw = (N * K * 2.0) / (u_ours * 1e3)
            print("  GEMV (%6d,%4d) M=%d: base=%7.2fus -> ours=%7.2fus  speedup=%5.2fx  bw=%6.1f GB/s" % (
                N, K, M, u_base, u_ours, u_base / u_ours, bw
            ))
            if M == 1:
                gemv_m1_results[(N, K)] = (u_base, u_ours, u_base / u_ours)

    try:
        from sglang.srt.layers.activation import SiluAndMul
        silu_and_mul = SiluAndMul()
    except Exception:
        def silu_and_mul(gu):
            h = gu.shape[-1] // 2
            return F.silu(gu[..., :h]) * gu[..., h:]

    swiglu_m1 = {}
    for I_dim, K in ((320, 2560), (160, 2560)):
        wgu = torch.randn(2 * I_dim, K, device=dev, dtype=torch.bfloat16).contiguous()
        for M in (1, 2, 4, 5, 8):
            x = torch.randn(M, K, device=dev, dtype=torch.bfloat16).contiguous()
            out = torch.empty((M, I_dim), device=dev, dtype=torch.bfloat16)
            u_base = bench_graph(50, lambda: silu_and_mul(F.linear(x, wgu)))
            u_ours = bench_graph(50, lambda: lib.mp31_bf16_gemv_swiglu_run(sp(), x.data_ptr(), wgu.data_ptr(), out.data_ptr(), M, I_dim, K))
            print("  SWIGLU (I=%3d,%4d) M=%d: base=%7.2fus -> ours=%7.2fus  speedup=%5.2fx" % (
                I_dim, K, M, u_base, u_ours, u_base / u_ours
            ))
            if M == 1:
                swiglu_m1[I_dim] = (u_base, u_ours, u_base / u_ours)

    from sglang.kernels.ops.moe import topk_softmax
    topk_m1 = None
    for M in (1, 2, 4, 5, 8, 16):
        logits = torch.randn(M, 512, device=dev, dtype=torch.bfloat16).contiguous()
        tw = torch.empty((M, 10), device=dev, dtype=torch.float32)
        ti = torch.empty((M, 10), device=dev, dtype=torch.int32)
        u_base = bench_graph(50, lambda: topk_softmax(tw, ti, logits, True))
        u_ours = bench_graph(50, lambda: lib.mp31_topk10_softmax_512_run(sp(), logits.data_ptr(), tw.data_ptr(), ti.data_ptr(), M, 1))
        print("  TOPK10 (512)      M=%2d: base=%7.2fus -> ours=%7.2fus  speedup=%5.2fx" % (
            M, u_base, u_ours, u_base / u_ours
        ))
        if M == 1:
            topk_m1 = (u_base, u_ours, u_base / u_ours)

    assert gemv_m1_results[(32, 2560)][2] >= 3.0, "GEMV (32,2560) M=1 < 3.0x"
    assert gemv_m1_results[(512, 2560)][2] >= 1.5, "GEMV (512,2560) M=1 < 1.5x"
    mink = 0 if (gemv_m1_results[(2560, 320)][1] < gemv_m1_results[(2560, 320)][0] and gemv_m1_results[(2560, 160)][1] < gemv_m1_results[(2560, 160)][0]) else 1024
    print("  RECOMMENDED QFNMX_BF16_GEMV_MINK=%d (2560x320=%.2f vs %.2fus, 2560x160=%.2f vs %.2fus)" % (
        mink,
        gemv_m1_results[(2560, 320)][1], gemv_m1_results[(2560, 320)][0],
        gemv_m1_results[(2560, 160)][1], gemv_m1_results[(2560, 160)][0],
    ))
    for I_dim in (320, 160):
        ub, uo, spx = swiglu_m1[I_dim]
        assert spx >= 1.8, "SWIGLU M=1 gate failed I=%d: %.2fx" % (I_dim, spx)
    assert topk_m1[1] <= 10.0 and topk_m1[2] >= 5.0, "TOPK10 M=1 gate failed: %.2fus %.2fx" % (topk_m1[1], topk_m1[2])

    print("\nALL MP31_BF16_GEMV CHECKS PASSED!")


if __name__ == "__main__":
    main()
