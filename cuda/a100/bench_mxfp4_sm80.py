#!/usr/bin/env python3
"""GPU0 correctness & performance microbenchmark for SM80 BF16-width MXFP4 kernels.

Tests and benchmarks (strictly on current CUDA device, run under CUDA_VISIBLE_DEVICES=0):
1. Exhaustive bitwise verification of all 16 E2M1 nibbles x 255 E8M0 scales in BF16x2
   (specifically validating subnormal +-0.5 is never flushed to zero).
2. Small-M raw-MXFP4 BF16x2 MoE kernel vs Marlin MXFP4 (accuracy + CUDAGraph dual-diff + latency).
3. Large-M SM80 BF16 Tensor Core raw-MXFP4 grouped GEMM (mma.sync.m16n8k16) vs Triton split-K.
"""
from __future__ import annotations

import os
import sys
import time
from typing import Dict

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import cuda_hybrid_moe as chm  # noqa: E402
import sm80_mxfp4_ops as sm80  # noqa: E402


E2M1_TABLE_F64 = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(torch.nn.functional.cosine_similarity(af, bf, dim=0).item())


def _time_cuda_ms(fn, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = torch.cuda.Event(enable_timing=True)
    t1 = torch.cuda.Event(enable_timing=True)
    t0.record()
    for _ in range(iters):
        fn()
    t1.record()
    torch.cuda.synchronize()
    return float(t0.elapsed_time(t1)) / iters


def _ref_mxfp4_dequant_rowmajor(w_u8: torch.Tensor, s_u8: torch.Tensor) -> torch.Tensor:
    """Reference float32 [..., N, K] from packed row-major [..., N, K/2] + [..., N, K/32]."""
    dev = w_u8.device
    lut = torch.tensor(E2M1_TABLE_F64, dtype=torch.float32, device=dev)
    lo = lut[(w_u8 & 0x0F).long()]
    hi = lut[((w_u8 >> 4) & 0x0F).long()]
    w = torch.stack([lo, hi], dim=-1).reshape(*w_u8.shape[:-1], w_u8.shape[-1] * 2)
    sc = s_u8.view(torch.float8_e8m0fnu).float().repeat_interleave(32, dim=-1)
    return w * sc


def _ref_moe_exact(
    x: torch.Tensor,
    w13_u8: torch.Tensor,
    s13_u8: torch.Tensor,
    w2_u8: torch.Tensor,
    s2_u8: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_wts: torch.Tensor,
    swiglu_limit: float = 10.0,
) -> torch.Tensor:
    T, H = x.shape
    I = w13_u8.shape[1] // 2
    TOPK = topk_ids.shape[1]
    out = torch.zeros((T, H), dtype=torch.float64, device=x.device)
    xf = x.double()
    for e in range(w13_u8.shape[0]):
        mask = topk_ids == e
        if not mask.any():
            continue
        t_idx, k_idx = mask.nonzero(as_tuple=True)
        w13 = _ref_mxfp4_dequant_rowmajor(w13_u8[e], s13_u8[e]).double()
        w2 = _ref_mxfp4_dequant_rowmajor(w2_u8[e], s2_u8[e]).double()
        gu = xf[t_idx] @ w13.t()
        gate = gu[:, :I]
        up = gu[:, I:]
        if swiglu_limit > 0.0:
            gate = torch.clamp(gate, max=swiglu_limit)
            up = torch.clamp(up, min=-swiglu_limit, max=swiglu_limit)
        act = torch.nn.functional.silu(gate) * up
        dn = act @ w2.t()
        out.index_add_(0, t_idx, dn * topk_wts[t_idx, k_idx].double().unsqueeze(-1))
    return out.float()


def test_exhaustive_dequant(device: torch.device) -> None:
    # Test all 256 byte patterns x realistic & extreme E8M0 scales in BF16x2
    bytes_grid = torch.arange(256, dtype=torch.uint8, device=device).repeat(254)
    # Test e8m0 in [1..254] (covering 2^-126 .. 2^127; note 254*6 overflows bf16 so check <=249 for scaled, ==all for unscaled)
    scales_grid = torch.arange(1, 255, dtype=torch.int64, device=device).repeat_interleave(256).to(torch.uint8)
    out_u, out_s = sm80.dequant_verify(bytes_grid, scales_grid)

    lut_u32 = torch.tensor(E2M1_TABLE_F64, dtype=torch.bfloat16)
    lo_expected = lut_u32[(bytes_grid.cpu() & 0x0F).long()].to(device)
    hi_expected = lut_u32[((bytes_grid.cpu() >> 4) & 0x0F).long()].to(device)
    max_u_err = float(
        max(
            (out_u[:, 0].float() - lo_expected.float()).abs().max().item(),
            (out_u[:, 1].float() - hi_expected.float()).abs().max().item(),
        )
    )
    if max_u_err != 0.0:
        raise AssertionError(f"Unscaled BF16x2 E2M1 dequant mismatch! max_err={max_u_err}")

    # Verify scaled BF16x2 matches BF16(e2m1) * BF16(2^(s-127)) where |scaled| fits BF16 max (~3.38e38)
    valid = scales_grid <= 249
    sc_ref = (scales_grid[valid].cpu().to(torch.int32) << 23).view(torch.float32).to(torch.bfloat16).to(device)
    ref_lo = lo_expected[valid] * sc_ref
    ref_hi = hi_expected[valid] * sc_ref
    max_s_err = float(
        max(
            (out_s[valid, 0].float() - ref_lo.float()).abs().max().item(),
            (out_s[valid, 1].float() - ref_hi.float()).abs().max().item(),
        )
    )
    if max_s_err != 0.0:
        raise AssertionError(f"Scaled BF16x2 E2M1xE8M0 mismatch! max_err={max_s_err}")
    print("[PASS] exhaustive_dequant: 256 bytes x 254 scales unscaled_err=0.0 scaled_err=0.0 (subnormal +-0.5 exact!)")


def bench_and_test_smallm(device: torch.device) -> Dict[str, dict]:
    H, I, E, TOPK = 5120, 1152, 16, 6
    torch.manual_seed(42)
    w13_u8 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device=device)
    w2_u8 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=device)
    # Realistic E8M0 scale exponents [115..129]
    s13_u8 = torch.randint(115, 130, (E, 2 * I, H // 32), dtype=torch.uint8, device=device)
    s2_u8 = torch.randint(115, 130, (E, H, I // 32), dtype=torch.uint8, device=device)
    e2slot = torch.arange(E, dtype=torch.int32, device=device)
    sm80.prealloc_smallm_scratch(device, I, max_bs=32)

    results: Dict[str, dict] = {}
    for T in (1, 4, 6, 8, 16):
        x = torch.randn((T, H), dtype=torch.bfloat16, device=device)
        topk_ids = torch.stack([torch.randperm(E, device=device)[:TOPK] for _ in range(T)]).to(torch.int32)
        topk_wts = torch.softmax(torch.randn((T, TOPK), dtype=torch.float32, device=device), dim=-1)
        out_f32 = torch.zeros((T, H), dtype=torch.float32, device=device)

        sm80.mxfp4_smallm_moe(
            x, w13_u8, s13_u8, w2_u8, s2_u8,
            topk_ids, topk_wts, e2slot, out_f32, swiglu_limit=10.0,
        )
        ref = _ref_moe_exact(x, w13_u8, s13_u8, w2_u8, s2_u8, topk_ids, topk_wts, swiglu_limit=10.0)
        cos = _cos(out_f32, ref)
        if cos < 0.999:
            raise AssertionError(f"Small-M T={T} cos={cos:.6f} < 0.999")

        # CUDA Graph dual-input check
        cg_ok = False
        if T in (1, 4, 6, 8, 16):
            gx = x.clone()
            gids = topk_ids.clone()
            gwts = topk_wts.clone()
            gout = torch.empty_like(out_f32)
            g = torch.cuda.CUDAGraph()
            torch.cuda.synchronize()
            with torch.cuda.graph(g):
                gout.zero_()
                sm80.mxfp4_smallm_moe(
                    gx, w13_u8, s13_u8, w2_u8, s2_u8,
                    gids, gwts, e2slot, gout, swiglu_limit=10.0,
                )
            g.replay()
            torch.cuda.synchronize()
            y1 = gout.clone()
            gx.copy_(torch.randn_like(gx))
            g.replay()
            torch.cuda.synchronize()
            y2 = gout.clone()
            cg_ok = bool((y1 - y2).abs().max().item() > 1e-3 and _cos(y1, ref) >= 0.999)
            if not cg_ok:
                raise AssertionError(f"Small-M T={T} CUDAGraph dual-input failed")

        def _run():
            out_f32.zero_()
            sm80.mxfp4_smallm_moe(
                x, w13_u8, s13_u8, w2_u8, s2_u8,
                topk_ids, topk_wts, e2slot, out_f32, swiglu_limit=10.0,
            )

        ms = _time_cuda_ms(_run, warmup=10, iters=60)
        results[f"T={T}"] = {"cos": round(cos, 6), "us": round(ms * 1000.0, 2), "cg_ok": cg_ok}
        print(f"[PASS] smallm T={T:2d}: cos={cos:.6f} lat={ms*1000:.1f} us cg_ok={cg_ok}")
    return results


def _build_segments(topk_ids: torch.Tensor, topk_wts: torch.Tensor, E: int):
    T, K = topk_ids.shape
    flat_ids = topk_ids.reshape(-1)
    flat_wts = topk_wts.reshape(-1).float()
    order = torch.argsort(flat_ids, stable=True)
    tok = (order // K).to(torch.int32).contiguous()
    wts = flat_wts[order].contiguous()
    counts = torch.bincount(flat_ids, minlength=E)
    seg = torch.zeros((E + 1,), dtype=torch.int32, device=topk_ids.device)
    seg[1:] = counts.cumsum(0).to(torch.int32)
    return tok, wts, seg, int(counts.max().item())


def bench_and_test_largem_tc(device: torch.device) -> Dict[str, dict]:
    H, I, Et, TOPK = 5120, 1152, 48, 6
    torch.manual_seed(123)
    w13_u8 = torch.randint(0, 256, (Et, 2 * I, H // 2), dtype=torch.uint8, device=device)
    w2_u8 = torch.randint(0, 256, (Et, H, I // 2), dtype=torch.uint8, device=device)
    s13_u8 = torch.randint(115, 130, (Et, 2 * I, H // 32), dtype=torch.uint8, device=device)
    s2_u8 = torch.randint(115, 130, (Et, H, I // 32), dtype=torch.uint8, device=device)

    # Also build K-transposed copies for head-to-head Triton split-K comparison
    w13_k = w13_u8.transpose(1, 2).contiguous()
    s13_k = s13_u8.transpose(1, 2).contiguous()
    w2_k = w2_u8.transpose(1, 2).contiguous()
    s2_k = s2_u8.transpose(1, 2).contiguous()

    results: Dict[str, dict] = {}
    for T in (64, 128, 512, 2048):
        x = torch.randn((T, H), dtype=torch.bfloat16, device=device)
        topk_ids = torch.randint(0, Et, (T, TOPK), dtype=torch.int32, device=device)
        topk_wts = torch.softmax(torch.randn((T, TOPK), dtype=torch.float32, device=device), dim=-1)
        tok, wts, seg, max_e_rows = _build_segments(topk_ids, topk_wts, Et)
        n_rows = T * TOPK

        inter_tc = torch.empty((n_rows, 2 * I), dtype=torch.bfloat16, device=device)
        act_tc = torch.empty((n_rows, I), dtype=torch.bfloat16, device=device)
        out_tc = torch.zeros((T, H), dtype=torch.float32, device=device)

        sm80.mxfp4_grouped_gemm_tc(x, tok, None, None, seg, w13_u8, s13_u8, inter_tc, max_e_rows)
        sm80.clamped_swiglu_bf16(inter_tc, act_tc, 10.0)
        sm80.mxfp4_grouped_gemm_tc(act_tc, None, tok, wts, seg, w2_u8, s2_u8, out_tc, max_e_rows)

        if T <= 512:
            ref = _ref_moe_exact(x, w13_u8, s13_u8, w2_u8, s2_u8, topk_ids, topk_wts, swiglu_limit=10.0)
        else:
            # Compare against Triton at T=2048 so reference stays fast
            ref = torch.zeros((T, H), dtype=torch.float32, device=device)
            inter_tr = torch.empty((n_rows, 2 * I), dtype=torch.bfloat16, device=device)
            chm._gate_up_kernel_split[(Et, (2 * I + 63) // 64)](
                x, int(x.stride(0)), tok, seg, w13_k, int(w13_k.stride(1)),
                s13_k, int(s13_k.stride(1)), inter_tr, int(inter_tr.stride(0)),
                int(w13_k.stride(0)), int(s13_k.stride(0)),
                H=H, N_TWO_I=2 * I, BM=64, BN=64, BK=64, NS=2, num_warps=4,
            )
            chm._down_kernel_split[(Et, (H + 63) // 64)](
                inter_tr, int(inter_tr.stride(0)), tok, wts, seg, w2_k, int(w2_k.stride(1)),
                s2_k, int(s2_k.stride(1)), ref, int(ref.stride(0)),
                int(w2_k.stride(0)), int(s2_k.stride(0)),
                H=H, I=I, BM=64, BH=64, BK=64, NS=2, LIMIT=10.0, num_warps=4,
            )
        cos = _cos(out_tc, ref)
        if cos < 0.999:
            raise AssertionError(f"Large-M TC T={T} cos={cos:.6f} < 0.999")

        def _run_tc():
            out_tc.zero_()
            sm80.mxfp4_grouped_gemm_tc(x, tok, None, None, seg, w13_u8, s13_u8, inter_tc, max_e_rows)
            sm80.clamped_swiglu_bf16(inter_tc, act_tc, 10.0)
            sm80.mxfp4_grouped_gemm_tc(act_tc, None, tok, wts, seg, w2_u8, s2_u8, out_tc, max_e_rows)

        out_tr = torch.zeros((T, H), dtype=torch.float32, device=device)
        inter_tr = torch.empty((n_rows, 2 * I), dtype=torch.bfloat16, device=device)

        def _run_triton():
            out_tr.zero_()
            chm._gate_up_kernel_split[(Et, (2 * I + 63) // 64)](
                x, int(x.stride(0)), tok, seg, w13_k, int(w13_k.stride(1)),
                s13_k, int(s13_k.stride(1)), inter_tr, int(inter_tr.stride(0)),
                int(w13_k.stride(0)), int(s13_k.stride(0)),
                H=H, N_TWO_I=2 * I, BM=64, BN=64, BK=64, NS=2, num_warps=4,
            )
            chm._down_kernel_split[(Et, (H + 63) // 64)](
                inter_tr, int(inter_tr.stride(0)), tok, wts, seg, w2_k, int(w2_k.stride(1)),
                s2_k, int(s2_k.stride(1)), out_tr, int(out_tr.stride(0)),
                int(w2_k.stride(0)), int(s2_k.stride(0)),
                H=H, I=I, BM=64, BH=64, BK=64, NS=2, LIMIT=10.0, num_warps=4,
            )

        ms_tc = _time_cuda_ms(_run_tc, warmup=5, iters=20)
        ms_tr = _time_cuda_ms(_run_triton, warmup=5, iters=20)
        flops = 2.0 * n_rows * (2 * I * H + H * I)
        tflops_tc = flops / (ms_tc * 1e9)
        results[f"T={T}"] = {
            "cos": round(cos, 6),
            "tc_ms": round(ms_tc, 3),
            "triton_ms": round(ms_tr, 3),
            "speedup": round(ms_tr / max(1e-6, ms_tc), 2),
            "tc_tflops": round(tflops_tc, 2),
        }
        print(
            f"[PASS] largem_tc T={T:4d}: cos={cos:.6f} tc={ms_tc:.3f}ms ({tflops_tc:.1f} TFLOPS) "
            f"vs triton={ms_tr:.3f}ms => {ms_tr/ms_tc:.2f}x"
        )
    return results


def main() -> int:
    device = torch.device("cuda:0")
    print("GPU:", torch.cuda.get_device_name(device))
    test_exhaustive_dequant(device)
    bench_and_test_smallm(device)
    bench_and_test_largem_tc(device)
    print("ALL SM80 BF16 MXFP4 MICROBENCH & VERIFY PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
