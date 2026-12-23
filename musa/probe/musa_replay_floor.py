#!/usr/bin/env python3
"""MUSA Graph Replay Floor & Hybrid Decode Sync-Break Audit (Route A Phase 0).

Standalone microbenchmark (no SGLang server dependency) that measures on an
isolated MUSA GPU:
  Section A: Minimal Triton kernel chain — eager vs MUSAGraph replay floor,
             host launch/sync gap, and per-kernel cost inside graph.
  Section B: 48-layer QFN-MXFP4 decode-shaped compute graph (H=2560, I=640) at
             bs in (1, 4, 16), measuring 240-kernel and 288-kernel steps.
  Section C: 40-layer DS41F hybrid decode sync-break floor (H=7168, K=8) at
             bs in (1, 4), comparing:
               - mode_a_stream_sync:    40x (GPU work + 3x D2H + stream.sync + H2D)
               - mode_b_event_overlap:  40x (3x D2H + record + async GPU + event.sync + H2D)
               - mode_c_unbroken_graph: 40x GPU work in a single unbroken MUSAGraph

Follows AGENTS.md §0.0.2 microbench rules:
  - Wall-clock budget per timed loop (`--budget-s`)
  - Dual distinct-input write verification (`differ=True` + eager parity)
  - All device/pinned buffers pre-allocated outside timing loops
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Callable

import torch

try:
    import torch_musa  # noqa: F401
except ImportError:
    pass

import triton
import triton.language as tl


@triton.jit
def _tiny_axpby_kernel(
    x_ptr,
    y_ptr,
    alpha,
    beta,
    n_elems,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elems
    val = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(y_ptr + offs, val * alpha + beta, mask=mask)


@triton.jit
def _rmsnorm_bf16_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    stride_row,
    eps,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    base = row * stride_row
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=mask, other=1.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / N
    rstd = tl.rsqrt(var + eps)
    y = x * rstd * w
    tl.store(out_ptr + base + offs, y.to(tl.bfloat16), mask=mask)


@triton.jit
def _silu_mul_bf16_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_elems,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elems
    g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    sig = 1.0 / (1.0 + tl.exp(-g))
    y = (g * sig) * u
    tl.store(out_ptr + offs, y.to(tl.bfloat16), mask=mask)


@triton.jit
def _residual_add_bf16_kernel(
    x_ptr,
    delta_ptr,
    out_ptr,
    n_elems,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elems
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    d = tl.load(delta_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs, (x + d).to(tl.bfloat16), mask=mask)


def _capture_zero_alloc_graph(fn: Callable[[], None], warmup: int = 3):
    """Warm up on a side stream (prevents first-capture allocator state) and capture MUSAGraph."""
    side = torch.musa.Stream()
    side.wait_stream(torch.musa.current_stream())
    with torch.musa.stream(side):
        for _ in range(warmup):
            fn()
    torch.musa.current_stream().wait_stream(side)
    torch.musa.synchronize()

    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        fn()
    torch.musa.synchronize()
    return graph


def _run_budgeted_iters(
    fn: Callable[[], None],
    *,
    budget_s: float,
    min_iters: int = 15,
    max_iters: int = 100,
) -> tuple[float, int]:
    """Run fn() under wall-clock budget and return (per_iter_ms, actual_iters)."""
    torch.musa.synchronize()
    t0 = time.perf_counter()
    iters = 0
    while iters < max_iters:
        fn()
        iters += 1
        if iters >= min_iters and (time.perf_counter() - t0) >= budget_s:
            break
    torch.musa.synchronize()
    total_ms = (time.perf_counter() - t0) * 1000.0
    return total_ms / iters, iters


def _measure_step_and_event_ms(
    fn: Callable[[], None],
    *,
    budget_s: float,
    min_iters: int = 15,
    max_iters: int = 80,
) -> tuple[float, float, float, int]:
    """Measure per-step sync wall time and GPU Event time over budgeted iterations.

    Returns (sync_wall_med_ms, gpu_event_med_ms, gpu_event_p99_ms, iters).
    """
    sync_samples: list[float] = []
    gpu_samples: list[float] = []
    torch.musa.synchronize()
    t_start = time.perf_counter()
    iters = 0
    while iters < max_iters:
        e0 = torch.musa.Event(enable_timing=True)
        e1 = torch.musa.Event(enable_timing=True)
        t0 = time.perf_counter()
        e0.record()
        fn()
        e1.record()
        torch.musa.synchronize()
        t1 = time.perf_counter()
        sync_samples.append((t1 - t0) * 1000.0)
        gpu_samples.append(float(e0.elapsed_time(e1)))
        iters += 1
        if iters >= min_iters and (t1 - t_start) >= budget_s:
            break
    gpu_sorted = sorted(gpu_samples)
    p99_idx = min(len(gpu_sorted) - 1, max(0, int(math.ceil(0.99 * len(gpu_sorted))) - 1))
    return (
        statistics.median(sync_samples),
        statistics.median(gpu_samples),
        gpu_sorted[p99_idx],
        iters,
    )


def _verify_dual_distinct_inputs(
    load_a: Callable[[], None],
    load_b: Callable[[], None],
    run_eager: Callable[[], torch.Tensor],
    run_graph: Callable[[], torch.Tensor],
    atol: float = 1e-2,
) -> dict:
    """Verify graph writes real output, differs between distinct inputs, and matches eager."""
    load_a()
    ref_a = run_eager().detach().float().cpu().clone()
    load_a()
    got_a = run_graph().detach().float().cpu().clone()

    load_b()
    ref_b = run_eager().detach().float().cpu().clone()
    load_b()
    got_b = run_graph().detach().float().cpu().clone()

    differ_graph = not torch.equal(got_a, got_b)
    differ_ref = not torch.equal(ref_a, ref_b)
    diff_ab_max = float((got_a - got_b).abs().max().item())
    err_a = float((got_a - ref_a).abs().max().item())
    err_b = float((got_b - ref_b).abs().max().item())
    max_abs_err = max(err_a, err_b)
    parity_ok = max_abs_err <= atol
    if not (differ_graph and differ_ref and diff_ab_max > 0.0 and parity_ok):
        raise RuntimeError(
            f"Dual-input verification failed: differ_graph={differ_graph} "
            f"differ_ref={differ_ref} diff_ab_max={diff_ab_max:.6g} "
            f"max_abs_err={max_abs_err:.6g} (atol={atol})"
        )
    return {
        "differ": bool(differ_graph and differ_ref),
        "diff_ab_max": round(diff_ab_max, 6),
        "max_abs_err": round(max_abs_err, 6),
        "parity_ok": parity_ok,
    }


def bench_section_a(device: torch.device, budget_s: float) -> list[dict]:
    """Section A: Minimal Triton elementwise graph replay floor & host launch gap."""
    n_elems = 2560
    block = 256
    grid = (triton.cdiv(n_elems, block),)
    results = []
    sub_budget = max(0.35, budget_s * 0.45)

    for n_kernels in (1, 48, 200, 600):
        bufs = [torch.empty(n_elems, device=device, dtype=torch.float32) for _ in range(n_kernels + 1)]
        src_a = torch.linspace(-1.0, 1.0, n_elems, device=device, dtype=torch.float32)
        src_b = src_a * -0.5 + 1.0

        def run_chain() -> torch.Tensor:
            for k in range(n_kernels):
                _tiny_axpby_kernel[grid](bufs[k], bufs[k + 1], 0.999, 0.001, n_elems, BLOCK=block)
            return bufs[-1]

        def load_a() -> None:
            bufs[0].copy_(src_a)

        def load_b() -> None:
            bufs[0].copy_(src_b)

        for _ in range(3):
            run_chain()
        torch.musa.synchronize()

        graph = _capture_zero_alloc_graph(run_chain, warmup=3)
        ver = _verify_dual_distinct_inputs(
            load_a,
            load_b,
            run_chain,
            lambda: (graph.replay(), bufs[-1])[1],
            atol=1e-4,
        )

        # Warmup and timed benchmarks
        for _ in range(5):
            run_chain()
        eager_batch_ms, eager_iters = _run_budgeted_iters(
            run_chain, budget_s=sub_budget, min_iters=15, max_iters=80
        )

        for _ in range(5):
            graph.replay()
        graph_batch_wall_ms, batch_iters = _run_budgeted_iters(
            graph.replay, budget_s=sub_budget, min_iters=20, max_iters=100
        )

        graph_sync_wall_ms, graph_gpu_event_ms, graph_gpu_p99_ms, ev_iters = _measure_step_and_event_ms(
            graph.replay, budget_s=sub_budget, min_iters=20, max_iters=80
        )

        host_gap_ms = graph_batch_wall_ms - graph_gpu_event_ms
        sync_overhead_ms = graph_sync_wall_ms - graph_gpu_event_ms
        us_per_kernel = (graph_gpu_event_ms * 1000.0) / n_kernels

        results.append(
            {
                "n_kernels": n_kernels,
                "eager_batch_wall_ms": round(eager_batch_ms, 4),
                "graph_batch_wall_ms": round(graph_batch_wall_ms, 4),
                "graph_sync_wall_ms": round(graph_sync_wall_ms, 4),
                "graph_gpu_event_ms": round(graph_gpu_event_ms, 4),
                "graph_gpu_event_p99_ms": round(graph_gpu_p99_ms, 4),
                "host_gap_per_step_ms": round(host_gap_ms, 4),
                "sync_overhead_ms": round(sync_overhead_ms, 4),
                "us_per_kernel": round(us_per_kernel, 3),
                "speedup_vs_eager_batch": round(eager_batch_ms / max(1e-6, graph_batch_wall_ms), 2),
                "iters": {"eager": eager_iters, "graph_batch": batch_iters, "graph_event": ev_iters},
                "verify": ver,
            }
        )
        del graph, bufs
        torch.musa.synchronize()
    return results


def bench_section_b(device: torch.device, budget_s: float) -> list[dict]:
    """Section B: 48-layer QFN-MXFP4 decode compute graph floor (H=2560, I=640)."""
    H, I, LAYERS = 2560, 640, 48
    results = []
    sub_budget = max(0.4, budget_s * 0.45)

    # Pre-allocate shared layer weights outside timing loops.
    torch.manual_seed(42)
    scale_in = 1.0 / math.sqrt(H)
    scale_mid = 1.0 / math.sqrt(I)
    norm_w = [torch.ones(H, device=device, dtype=torch.bfloat16) for _ in range(LAYERS)]
    w_gate = [(torch.randn(H, I, device=device, dtype=torch.float32) * scale_in).to(torch.bfloat16) for _ in range(LAYERS)]
    w_up = [(torch.randn(H, I, device=device, dtype=torch.float32) * scale_in).to(torch.bfloat16) for _ in range(LAYERS)]
    w_down = [(torch.randn(I, H, device=device, dtype=torch.float32) * scale_mid).to(torch.bfloat16) for _ in range(LAYERS)]

    for extra_kernel_per_layer in (0, 1):
        # extra=0 => 5 kernels/layer (RMSNorm, mm_gate, mm_up, SiLU_mul, mm_down) => 240 kernels
        # extra=1 => 6 kernels/layer (+ explicit residual_add kernel) => 288 kernels
        kernels_per_layer = 5 + extra_kernel_per_layer
        total_kernels = LAYERS * kernels_per_layer

        for bs in (1, 4, 16):
            x_in = torch.empty(bs, H, device=device, dtype=torch.bfloat16)
            x_cur = torch.empty(bs, H, device=device, dtype=torch.bfloat16)
            x_norm = torch.empty(bs, H, device=device, dtype=torch.bfloat16)
            g_buf = torch.empty(bs, I, device=device, dtype=torch.bfloat16)
            u_buf = torch.empty(bs, I, device=device, dtype=torch.bfloat16)
            act_buf = torch.empty(bs, I, device=device, dtype=torch.bfloat16)
            out_buf = torch.empty(bs, H, device=device, dtype=torch.bfloat16)

            src_a = (torch.randn(bs, H, device=device, dtype=torch.float32) * 0.5).to(torch.bfloat16)
            src_b = (src_a.float() * -0.5 + 0.35).to(torch.bfloat16)

            n_act = bs * I
            n_hidden = bs * H
            grid_act = (triton.cdiv(n_act, 256),)
            grid_hid = (triton.cdiv(n_hidden, 256),)

            def run_step() -> torch.Tensor:
                x_cur.copy_(x_in)
                for l_idx in range(LAYERS):
                    _rmsnorm_bf16_kernel[(bs,)](
                        x_cur, norm_w[l_idx], x_norm, H, 1e-6, N=H, BLOCK=4096
                    )
                    torch.mm(x_norm, w_gate[l_idx], out=g_buf)
                    torch.mm(x_norm, w_up[l_idx], out=u_buf)
                    _silu_mul_bf16_kernel[grid_act](g_buf, u_buf, act_buf, n_act, BLOCK=256)
                    torch.mm(act_buf, w_down[l_idx], out=out_buf)
                    if extra_kernel_per_layer:
                        _residual_add_bf16_kernel[grid_hid](
                            x_cur, out_buf, x_cur, n_hidden, BLOCK=256
                        )
                    else:
                        # Fold residual update in-place via preallocated op
                        x_cur.add_(out_buf)
                return x_cur

            def load_a() -> None:
                x_in.copy_(src_a)

            def load_b() -> None:
                x_in.copy_(src_b)

            graph = _capture_zero_alloc_graph(run_step, warmup=3)
            ver = _verify_dual_distinct_inputs(
                load_a,
                load_b,
                run_step,
                lambda: (graph.replay(), x_cur)[1],
                atol=1e-2,
            )

            load_a()
            for _ in range(3):
                run_step()
            eager_batch_ms, eager_iters = _run_budgeted_iters(
                run_step, budget_s=sub_budget, min_iters=15, max_iters=60
            )

            for _ in range(3):
                graph.replay()
            graph_batch_wall_ms, batch_iters = _run_budgeted_iters(
                graph.replay, budget_s=sub_budget, min_iters=15, max_iters=80
            )

            graph_sync_wall_ms, graph_gpu_event_ms, graph_gpu_p99_ms, ev_iters = _measure_step_and_event_ms(
                graph.replay, budget_s=sub_budget, min_iters=15, max_iters=60
            )

            # Weight bytes touched across 48 layers (BF16 synthetic traffic reference)
            bytes_per_layer = (H * I * 3 + H) * 2
            total_weight_mb = (LAYERS * bytes_per_layer) / 1e6

            results.append(
                {
                    "bs": bs,
                    "kernels_per_layer": kernels_per_layer,
                    "total_kernels": total_kernels,
                    "weight_traffic_mb": round(total_weight_mb, 2),
                    "eager_batch_wall_ms": round(eager_batch_ms, 3),
                    "graph_batch_wall_ms": round(graph_batch_wall_ms, 3),
                    "graph_sync_wall_ms": round(graph_sync_wall_ms, 3),
                    "graph_gpu_event_ms": round(graph_gpu_event_ms, 3),
                    "graph_gpu_event_p99_ms": round(graph_gpu_p99_ms, 3),
                    "host_gap_per_step_ms": round(graph_batch_wall_ms - graph_gpu_event_ms, 3),
                    "sync_overhead_ms": round(graph_sync_wall_ms - graph_gpu_event_ms, 3),
                    "speedup_vs_eager_batch": round(eager_batch_ms / max(1e-6, graph_batch_wall_ms), 2),
                    "iters": {"eager": eager_iters, "graph_batch": batch_iters, "graph_event": ev_iters},
                    "verify": ver,
                }
            )
            del graph
            torch.musa.synchronize()
    return results


def bench_section_c(device: torch.device, budget_s: float) -> list[dict]:
    """Section C: 40-layer DS41F hybrid decode sync-break floor (H=7168, K=8)."""
    H, D_PROJ, K, LAYERS = 7168, 512, 8, 40
    results = []
    sub_budget = max(0.5, budget_s * 0.5)

    torch.manual_seed(123)
    w_up = [(torch.randn(H, D_PROJ, device=device, dtype=torch.float32) * (1.0 / math.sqrt(H))).to(torch.bfloat16) for _ in range(LAYERS)]
    w_dn = [(torch.randn(D_PROJ, H, device=device, dtype=torch.float32) * (1.0 / math.sqrt(D_PROJ))).to(torch.bfloat16) for _ in range(LAYERS)]

    for bs in (1, 4):
        x_in = torch.empty(bs, H, device=device, dtype=torch.bfloat16)
        x_gpu = torch.empty(bs, H, device=device, dtype=torch.bfloat16)
        tmp_gpu = torch.empty(bs, D_PROJ, device=device, dtype=torch.bfloat16)
        hot_out_gpu = torch.empty(bs, H, device=device, dtype=torch.bfloat16)
        ids_gpu = torch.empty(bs, K, device=device, dtype=torch.int32)
        wts_gpu = torch.empty(bs, K, device=device, dtype=torch.float32)
        out_gpu = torch.empty(bs, H, device=device, dtype=torch.float32)

        # Pinned host staging buffers matching tools/qfnmx_cpu_moe.py D2H + H2D sizes
        x_pin = torch.empty(bs, H, dtype=torch.bfloat16, pin_memory=True)
        ids_pin = torch.empty(bs, K, dtype=torch.int32, pin_memory=True)
        wts_pin = torch.empty(bs, K, dtype=torch.float32, pin_memory=True)
        out_pin = torch.empty(bs, H, dtype=torch.float32, pin_memory=True)

        src_x_a = (torch.randn(bs, H, device=device, dtype=torch.float32) * 0.25).to(torch.bfloat16)
        src_x_b = (src_x_a.float() * -0.5 + 0.25).to(torch.bfloat16)
        src_ids = torch.arange(K, device=device, dtype=torch.int32).unsqueeze(0).repeat(bs, 1)
        src_wts = torch.full((bs, K), 1.0 / K, device=device, dtype=torch.float32)
        ids_gpu.copy_(src_ids)
        wts_gpu.copy_(src_wts)

        d2h_ev = torch.musa.Event()

        def gpu_layer_work(l_idx: int) -> None:
            torch.mm(x_gpu, w_up[l_idx], out=tmp_gpu)
            torch.mm(tmp_gpu, w_dn[l_idx], out=hot_out_gpu)

        def run_mode_a() -> torch.Tensor:
            x_gpu.copy_(x_in)
            for l_idx in range(LAYERS):
                gpu_layer_work(l_idx)
                ids_pin.copy_(ids_gpu, non_blocking=True)
                wts_pin.copy_(wts_gpu, non_blocking=True)
                x_pin.copy_(x_gpu, non_blocking=True)
                torch.musa.current_stream().synchronize()
                # Host-side light touch mimicking D2H->CPU->H2D visibility without heavy GEMM
                out_pin.copy_(x_pin)
                out_gpu.copy_(out_pin, non_blocking=True)
                x_gpu.copy_(hot_out_gpu)
            torch.musa.synchronize()
            out_gpu.add_(x_gpu.float())
            return out_gpu

        def run_mode_b() -> torch.Tensor:
            x_gpu.copy_(x_in)
            for l_idx in range(LAYERS):
                ids_pin.copy_(ids_gpu, non_blocking=True)
                wts_pin.copy_(wts_gpu, non_blocking=True)
                x_pin.copy_(x_gpu, non_blocking=True)
                d2h_ev.record(torch.musa.current_stream(device))
                gpu_layer_work(l_idx)
                d2h_ev.synchronize()
                out_pin.copy_(x_pin)
                out_gpu.copy_(out_pin, non_blocking=True)
                x_gpu.copy_(hot_out_gpu)
            torch.musa.synchronize()
            out_gpu.add_(x_gpu.float())
            return out_gpu

        def run_mode_c() -> torch.Tensor:
            x_gpu.copy_(x_in)
            for l_idx in range(LAYERS):
                gpu_layer_work(l_idx)
                x_gpu.copy_(hot_out_gpu)
            out_gpu.copy_(x_gpu)
            return out_gpu

        def load_a() -> None:
            x_in.copy_(src_x_a)

        def load_b() -> None:
            x_in.copy_(src_x_b)

        graph_c = _capture_zero_alloc_graph(run_mode_c, warmup=3)

        # Dual-input verification for Mode A, Mode B, and Mode C (graph)
        # Note: Mode A/B combine H2D + GPU hot work, while Mode C runs unbroken GPU graph,
        # so verify Mode A vs Mode B parity and Mode C vs eager Mode C parity separately.
        ver_ab = _verify_dual_distinct_inputs(
            load_a, load_b, run_mode_a, run_mode_b, atol=1e-3
        )
        ver_c = _verify_dual_distinct_inputs(
            load_a, load_b, run_mode_c, lambda: (graph_c.replay(), out_gpu)[1], atol=1e-3
        )

        load_a()
        for _ in range(3):
            run_mode_a()
        mode_a_ms, iters_a = _run_budgeted_iters(
            run_mode_a, budget_s=sub_budget, min_iters=15, max_iters=60
        )

        for _ in range(3):
            run_mode_b()
        mode_b_ms, iters_b = _run_budgeted_iters(
            run_mode_b, budget_s=sub_budget, min_iters=15, max_iters=60
        )

        for _ in range(3):
            run_mode_c()
        mode_c_eager_ms, iters_ce = _run_budgeted_iters(
            run_mode_c, budget_s=sub_budget, min_iters=15, max_iters=60
        )

        for _ in range(3):
            graph_c.replay()
        mode_c_batch_ms, iters_cb = _run_budgeted_iters(
            graph_c.replay, budget_s=sub_budget, min_iters=20, max_iters=80
        )
        mode_c_sync_ms, mode_c_gpu_ms, mode_c_gpu_p99_ms, iters_cev = _measure_step_and_event_ms(
            graph_c.replay, budget_s=sub_budget, min_iters=20, max_iters=60
        )

        results.append(
            {
                "bs": bs,
                "layers": LAYERS,
                "mode_a_stream_sync_ms": round(mode_a_ms, 3),
                "mode_a_per_layer_us": round(mode_a_ms * 1000.0 / LAYERS, 1),
                "mode_b_event_overlap_ms": round(mode_b_ms, 3),
                "mode_b_per_layer_us": round(mode_b_ms * 1000.0 / LAYERS, 1),
                "mode_c_eager_ms": round(mode_c_eager_ms, 3),
                "mode_c_graph_batch_ms": round(mode_c_batch_ms, 3),
                "mode_c_graph_sync_ms": round(mode_c_sync_ms, 3),
                "mode_c_graph_gpu_ms": round(mode_c_gpu_ms, 3),
                "mode_c_graph_gpu_p99_ms": round(mode_c_gpu_p99_ms, 3),
                "mode_c_per_layer_us": round(mode_c_gpu_ms * 1000.0 / LAYERS, 1),
                "recoverable_sync_vs_a_ms": round(mode_a_ms - mode_c_gpu_ms, 3),
                "recoverable_sync_vs_b_ms": round(mode_b_ms - mode_c_gpu_ms, 3),
                "recoverable_per_layer_vs_b_us": round((mode_b_ms - mode_c_gpu_ms) * 1000.0 / LAYERS, 1),
                "iters": {
                    "mode_a": iters_a,
                    "mode_b": iters_b,
                    "mode_c_eager": iters_ce,
                    "mode_c_batch": iters_cb,
                    "mode_c_event": iters_cev,
                },
                "verify_ab": ver_ab,
                "verify_c": ver_c,
            }
        )
        del graph_c
        torch.musa.synchronize()
    return results


def _print_summary(report: dict) -> None:
    meta = report["meta"]
    print(f"=== MUSA Replay Floor Audit ({meta['device_name']}, cap={meta['capability']}, torch={meta['torch_version']}) ===")
    print("\n[Section A] Minimal Graph Replay Floor (2560-elem Triton chain)")
    print(f"{'kernels':>8} {'eager_ms':>10} {'graph_batch':>12} {'graph_sync':>11} {'gpu_ev_ms':>10} {'host_gap':>9} {'us/kern':>8} {'differ':>7}")
    for r in report["section_a"]:
        print(
            f"{r['n_kernels']:>8d} {r['eager_batch_wall_ms']:>10.3f} {r['graph_batch_wall_ms']:>12.3f} "
            f"{r['graph_sync_wall_ms']:>11.3f} {r['graph_gpu_event_ms']:>10.3f} "
            f"{r['host_gap_per_step_ms']:>9.3f} {r['us_per_kernel']:>8.2f} {str(r['verify']['differ']):>7}"
        )

    print("\n[Section B] 48-Layer QFN-MXFP4 Compute Graph Floor (H=2560, I=640)")
    print(f"{'bs':>4} {'kerns':>6} {'eager_ms':>10} {'graph_batch':>12} {'graph_sync':>11} {'gpu_ev_ms':>10} {'host_gap':>9} {'speedup':>8} {'differ':>7}")
    for r in report["section_b"]:
        print(
            f"{r['bs']:>4d} {r['total_kernels']:>6d} {r['eager_batch_wall_ms']:>10.3f} "
            f"{r['graph_batch_wall_ms']:>12.3f} {r['graph_sync_wall_ms']:>11.3f} "
            f"{r['graph_gpu_event_ms']:>10.3f} {r['host_gap_per_step_ms']:>9.3f} "
            f"{r['speedup_vs_eager_batch']:>7.2f}x {str(r['verify']['differ']):>7}"
        )

    print("\n[Section C] 40-Layer DS41F Hybrid Sync-Break Floor (H=7168, K=8)")
    print(f"{'bs':>4} {'modeA_sync':>11} {'modeB_ev':>10} {'modeC_gpu':>10} {'modeC_batch':>12} {'recov_A':>9} {'recov_B':>9} {'us/L_recovB':>12} {'differ':>7}")
    for r in report["section_c"]:
        ok = r["verify_ab"]["differ"] and r["verify_c"]["differ"]
        print(
            f"{r['bs']:>4d} {r['mode_a_stream_sync_ms']:>11.3f} {r['mode_b_event_overlap_ms']:>10.3f} "
            f"{r['mode_c_graph_gpu_ms']:>10.3f} {r['mode_c_graph_batch_ms']:>12.3f} "
            f"{r['recoverable_sync_vs_a_ms']:>9.3f} {r['recoverable_sync_vs_b_ms']:>9.3f} "
            f"{r['recoverable_per_layer_vs_b_us']:>12.1f} {str(ok):>7}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure MUSA graph replay floor & hybrid sync break overhead.")
    parser.add_argument("--budget-s", type=float, default=1.5, help="Wall-clock budget per sub-benchmark (s)")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    if not torch.musa.is_available():
        print("ERROR: torch.musa is not available", file=sys.stderr)
        return 2

    device = torch.device("musa:0")
    props = torch.musa.get_device_properties(0)
    t_wall0 = time.perf_counter()

    sec_a = bench_section_a(device, args.budget_s)
    sec_b = bench_section_b(device, args.budget_s)
    sec_c = bench_section_c(device, args.budget_s)

    report = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "device_name": str(getattr(props, "name", "unknown")),
            "capability": f"{getattr(props, 'major', '?')}.{getattr(props, 'minor', '?')}",
            "multi_processor_count": int(getattr(props, "multi_processor_count", 0)),
            "torch_version": str(torch.__version__),
            "triton_version": str(getattr(triton, "__version__", "unknown")),
            "budget_s": args.budget_s,
            "total_runtime_s": round(time.perf_counter() - t_wall0, 2),
        },
        "section_a": sec_a,
        "section_b": sec_b,
        "section_c": sec_c,
    }
    _print_summary(report)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nSaved JSON report to {args.json_out}")
    print(f"ALL PASS (total runtime {report['meta']['total_runtime_s']:.2f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
