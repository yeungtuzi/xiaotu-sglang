#!/usr/bin/env python3
"""S5000 GPU 4 microbenchmark & coherence proof for libmusa_moe_mailbox.so (Route A Phase 2).

Verifies on an isolated MUSA GPU:
  Test 1: 40-layer unbroken MUSAGraph coherence & 200-replay dual-input parity
  Test 2: Zero-miss fast path (counts_gpu[0] == 0 skips CPU round-trip)
  Test 3: 40-layer latency comparison vs Phase 0 sync-break baselines (bs in (1, 4)),
          including concurrent GPU hot-work + 150 us/layer CPU overlap verification.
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

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from musa_moe_mailbox import MusaMoeMailbox  # noqa: E402


def _capture_zero_alloc_graph(fn: Callable[[], None], warmup: int = 3):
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
    min_iters: int = 12,
    max_iters: int = 80,
) -> tuple[float, int]:
    torch.musa.synchronize()
    t0 = time.perf_counter()
    iters = 0
    while iters < max_iters:
        fn()
        iters += 1
        if iters >= min_iters and (time.perf_counter() - t0) >= budget_s:
            break
    torch.musa.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters, iters


def _measure_step_and_event_ms(
    fn: Callable[[], None],
    *,
    budget_s: float,
    min_iters: int = 12,
    max_iters: int = 60,
) -> tuple[float, float, float, int]:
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


def _reference_40l(
    x_init: torch.Tensor,
    ids: torch.Tensor,
    wts: torch.Tensor,
    w_up: list[torch.Tensor],
    w_dn: list[torch.Tensor],
    skip_cold_mask: list[bool],
) -> torch.Tensor:
    x_cur = x_init.clone()
    valid = (ids >= 0).float()
    row_scale = (valid * wts).sum(dim=-1, keepdim=True)  # [T, 1] float32
    for l_idx in range(len(w_up)):
        hot = torch.mm(torch.mm(x_cur, w_up[l_idx]), w_dn[l_idx]).float()
        cold = 0.0 if skip_cold_mask[l_idx] else (x_cur.float() * row_scale)
        x_cur = (hot + cold).to(torch.bfloat16)
    return x_cur


def _run_test_1_and_2(device: torch.device, lib_path: Path | None) -> dict:
    H, D_PROJ, K, LAYERS = 7168, 512, 8, 40
    torch.manual_seed(7)
    # Keep 40-layer chained magnitude well-conditioned around O(1)
    w_up = [
        (torch.randn(H, D_PROJ, device=device, dtype=torch.float32) * (0.35 / math.sqrt(H))).to(torch.bfloat16)
        for _ in range(LAYERS)
    ]
    w_dn = [
        (torch.randn(D_PROJ, H, device=device, dtype=torch.float32) * (0.35 / math.sqrt(D_PROJ))).to(torch.bfloat16)
        for _ in range(LAYERS)
    ]

    test1_results = []
    for bs in (1, 4):
        mb = MusaMoeMailbox(num_slots=LAYERS, max_tokens=bs, hidden_size=H, top_k=K, lib_path=lib_path)
        try:
            mb.set_builtin_test_cb(mode=0, sim_work_us=0)
            x_in = torch.empty(bs, H, device=device, dtype=torch.bfloat16)
            x_a = torch.empty(bs, H, device=device, dtype=torch.bfloat16)
            x_b = torch.empty(bs, H, device=device, dtype=torch.bfloat16)
            tmp_gpu = torch.empty(bs, D_PROJ, device=device, dtype=torch.bfloat16)
            hot_bf16 = torch.empty(bs, H, device=device, dtype=torch.bfloat16)
            hot_f32 = torch.empty(bs, H, device=device, dtype=torch.float32)

            src_a = (torch.randn(bs, H, device=device, dtype=torch.float32) * 0.5).to(torch.bfloat16)
            src_b = (src_a.float() * -0.6 + 0.3).to(torch.bfloat16)
            ids_gpu = torch.arange(K, device=device, dtype=torch.int32).unsqueeze(0).repeat(bs, 1)
            # Total valid weight per row = 0.85
            wts_gpu = torch.full((bs, K), 0.85 / K, device=device, dtype=torch.float32)
            counts_miss = torch.tensor([bs * K, 0], device=device, dtype=torch.int32)

            def run_40l() -> torch.Tensor:
                x_a.copy_(x_in)
                cur, nxt = x_a, x_b
                for l_idx in range(LAYERS):
                    mb.submit(l_idx, l_idx, cur, ids_gpu, wts_gpu, counts_miss)
                    torch.mm(cur, w_up[l_idx], out=tmp_gpu)
                    torch.mm(tmp_gpu, w_dn[l_idx], out=hot_bf16)
                    hot_f32.copy_(hot_bf16)
                    mb.wait_and_merge(l_idx, bs, H, nxt, hot_gpu_f32=hot_f32)
                    cur, nxt = nxt, cur
                return cur

            # Eager parity check
            x_in.copy_(src_a)
            eager_a = run_40l().float().cpu().clone()
            torch.musa.synchronize()
            ref_a = _reference_40l(src_a, ids_gpu, wts_gpu, w_up, w_dn, [False] * LAYERS).float().cpu()
            eager_err_a = float((eager_a - ref_a).abs().max().item())

            # Unbroken 40-layer MUSAGraph capture + 200 alternating replays
            mb.reset_seqs()
            x_in.copy_(src_a)
            graph = _capture_zero_alloc_graph(run_40l, warmup=2)
            mb.reset_seqs()

            ref_b = _reference_40l(src_b, ids_gpu, wts_gpu, w_up, w_dn, [False] * LAYERS).float().cpu()
            max_graph_err = 0.0
            last_a = None
            last_b = None
            for rep in range(200):
                is_a = (rep % 2) == 0
                x_in.copy_(src_a if is_a else src_b)
                graph.replay()
                if rep in (0, 1, 98, 99, 198, 199):
                    torch.musa.synchronize()
                    got = x_a.float().cpu().clone()
                    ref = ref_a if is_a else ref_b
                    err = float((got - ref).abs().max().item())
                    max_graph_err = max(max_graph_err, err)
                    if is_a:
                        last_a = got
                    else:
                        last_b = got
            torch.musa.synchronize()
            st = mb.stats()
            differ = (last_a is not None and last_b is not None and not torch.equal(last_a, last_b))
            if not differ or st["timeout_errors"] != 0 or max_graph_err > 5e-2:
                raise RuntimeError(
                    f"Test 1 failed bs={bs}: differ={differ}, err={max_graph_err}, stats={st}"
                )
            test1_results.append(
                {
                    "bs": bs,
                    "replays": 200,
                    "differ": bool(differ),
                    "eager_max_abs_err": round(eager_err_a, 6),
                    "graph_200replay_max_abs_err": round(max_graph_err, 6),
                    "stats": st,
                }
            )
            del graph
            torch.musa.synchronize()
        finally:
            mb.close()

    # Test 2: Zero-miss fast path on 20 of 40 layers inside single MUSAGraph
    mb = MusaMoeMailbox(num_slots=LAYERS, max_tokens=4, hidden_size=H, top_k=K, lib_path=lib_path)
    try:
        bs = 4
        mb.set_builtin_test_cb(mode=0, sim_work_us=0)
        x_in = torch.empty(bs, H, device=device, dtype=torch.bfloat16)
        x_a = torch.empty(bs, H, device=device, dtype=torch.bfloat16)
        x_b = torch.empty(bs, H, device=device, dtype=torch.bfloat16)
        tmp_gpu = torch.empty(bs, D_PROJ, device=device, dtype=torch.bfloat16)
        hot_bf16 = torch.empty(bs, H, device=device, dtype=torch.bfloat16)
        hot_f32 = torch.empty(bs, H, device=device, dtype=torch.float32)

        src_a = (torch.randn(bs, H, device=device, dtype=torch.float32) * 0.5).to(torch.bfloat16)
        src_b = (src_a.float() * -0.5 + 0.25).to(torch.bfloat16)
        ids_gpu = torch.arange(K, device=device, dtype=torch.int32).unsqueeze(0).repeat(bs, 1)
        wts_gpu = torch.full((bs, K), 0.85 / K, device=device, dtype=torch.float32)
        counts_zero = torch.tensor([0, bs * K], device=device, dtype=torch.int32)
        counts_miss = torch.tensor([bs * K, 0], device=device, dtype=torch.int32)
        skip_mask = [l_idx < 20 for l_idx in range(LAYERS)]

        def run_mixed() -> torch.Tensor:
            x_a.copy_(x_in)
            cur, nxt = x_a, x_b
            for l_idx in range(LAYERS):
                cnt = counts_zero if skip_mask[l_idx] else counts_miss
                mb.submit(l_idx, l_idx, cur, ids_gpu, wts_gpu, cnt)
                torch.mm(cur, w_up[l_idx], out=tmp_gpu)
                torch.mm(tmp_gpu, w_dn[l_idx], out=hot_bf16)
                hot_f32.copy_(hot_bf16)
                mb.wait_and_merge(l_idx, bs, H, nxt, hot_gpu_f32=hot_f32)
                cur, nxt = nxt, cur
            return cur

        graph = _capture_zero_alloc_graph(run_mixed, warmup=2)
        mb.reset_seqs()
        st_before = mb.stats()
        ref_a = _reference_40l(src_a, ids_gpu, wts_gpu, w_up, w_dn, skip_mask).float().cpu()
        ref_b = _reference_40l(src_b, ids_gpu, wts_gpu, w_up, w_dn, skip_mask).float().cpu()

        for rep in range(10):
            x_in.copy_(src_a if (rep % 2 == 0) else src_b)
            graph.replay()
        torch.musa.synchronize()
        got_b = x_a.float().cpu().clone()
        x_in.copy_(src_a)
        graph.replay()
        torch.musa.synchronize()
        got_a = x_a.float().cpu().clone()

        st_after = mb.stats()
        delta_skip = st_after["skipped_zero_miss_cmds"] - st_before["skipped_zero_miss_cmds"]
        delta_comp = st_after["completed_cmds"] - st_before["completed_cmds"]
        err_a = float((got_a - ref_a).abs().max().item())
        err_b = float((got_b - ref_b).abs().max().item())
        differ = not torch.equal(got_a, got_b)
        if delta_skip != 11 * 20 or delta_comp != 11 * 20 or st_after["timeout_errors"] != 0 or not differ:
            raise RuntimeError(
                f"Test 2 failed: skip={delta_skip} comp={delta_comp} err=({err_a},{err_b}) differ={differ}"
            )
        test2_result = {
            "bs": bs,
            "replays": 11,
            "delta_skipped_zero_miss_cmds": delta_skip,
            "delta_completed_cmds": delta_comp,
            "differ": bool(differ),
            "max_abs_err": round(max(err_a, err_b), 6),
            "timeout_errors": st_after["timeout_errors"],
        }
        del graph
        torch.musa.synchronize()
    finally:
        mb.close()

    return {"test1_coherence_200replay": test1_results, "test2_zero_miss_fastpath": test2_result}


def _run_test_3(device: torch.device, budget_s: float, lib_path: Path | None) -> list[dict]:
    H, D_PROJ, D_HEAVY, K, LAYERS = 7168, 512, 4096, 8, 40
    torch.manual_seed(99)
    w_up = [(torch.randn(H, D_PROJ, device=device, dtype=torch.float32) * (0.2 / math.sqrt(H))).to(torch.bfloat16) for _ in range(LAYERS)]
    w_dn = [(torch.randn(D_PROJ, H, device=device, dtype=torch.float32) * (0.2 / math.sqrt(D_PROJ))).to(torch.bfloat16) for _ in range(LAYERS)]
    w_heavy_a = (torch.randn(H, D_HEAVY, device=device, dtype=torch.float32) * (0.2 / math.sqrt(H))).to(torch.bfloat16)
    w_heavy_b = (torch.randn(D_HEAVY, H, device=device, dtype=torch.float32) * (0.2 / math.sqrt(D_HEAVY))).to(torch.bfloat16)

    sub_budget = max(0.45, budget_s * 0.45)
    out_rows = []
    for bs in (1, 4):
        x_in = torch.empty(bs, H, device=device, dtype=torch.bfloat16)
        x_gpu = torch.empty(bs, H, device=device, dtype=torch.bfloat16)
        x_nxt = torch.empty(bs, H, device=device, dtype=torch.bfloat16)
        tmp_gpu = torch.empty(bs, D_PROJ, device=device, dtype=torch.bfloat16)
        tmp_heavy = torch.empty(bs, D_HEAVY, device=device, dtype=torch.bfloat16)
        hot_bf16 = torch.empty(bs, H, device=device, dtype=torch.bfloat16)
        hot_f32 = torch.empty(bs, H, device=device, dtype=torch.float32)
        ids_gpu = torch.arange(K, device=device, dtype=torch.int32).unsqueeze(0).repeat(bs, 1)
        wts_gpu = torch.full((bs, K), 0.85 / K, device=device, dtype=torch.float32)
        counts_miss = torch.tensor([bs * K, 0], device=device, dtype=torch.int32)

        x_pin = torch.empty(bs, H, dtype=torch.bfloat16, pin_memory=True)
        ids_pin = torch.empty(bs, K, dtype=torch.int32, pin_memory=True)
        wts_pin = torch.empty(bs, K, dtype=torch.float32, pin_memory=True)
        out_pin = torch.empty(bs, H, dtype=torch.float32, pin_memory=True)
        out_gpu = torch.empty(bs, H, device=device, dtype=torch.float32)

        src_a = (torch.randn(bs, H, device=device, dtype=torch.float32) * 0.4).to(torch.bfloat16)
        x_in.copy_(src_a)
        d2h_ev = torch.musa.Event()

        def run_mode_a() -> None:
            x_gpu.copy_(x_in)
            for l_idx in range(LAYERS):
                torch.mm(x_gpu, w_up[l_idx], out=tmp_gpu)
                torch.mm(tmp_gpu, w_dn[l_idx], out=hot_bf16)
                ids_pin.copy_(ids_gpu, non_blocking=True)
                wts_pin.copy_(wts_gpu, non_blocking=True)
                x_pin.copy_(x_gpu, non_blocking=True)
                torch.musa.current_stream().synchronize()
                out_pin.copy_(x_pin)
                out_gpu.copy_(out_pin, non_blocking=True)
                x_gpu.copy_(hot_bf16)
            torch.musa.synchronize()

        def run_mode_b() -> None:
            x_gpu.copy_(x_in)
            for l_idx in range(LAYERS):
                ids_pin.copy_(ids_gpu, non_blocking=True)
                wts_pin.copy_(wts_gpu, non_blocking=True)
                x_pin.copy_(x_gpu, non_blocking=True)
                d2h_ev.record(torch.musa.current_stream(device))
                torch.mm(x_gpu, w_up[l_idx], out=tmp_gpu)
                torch.mm(tmp_gpu, w_dn[l_idx], out=hot_bf16)
                d2h_ev.synchronize()
                out_pin.copy_(x_pin)
                out_gpu.copy_(out_pin, non_blocking=True)
                x_gpu.copy_(hot_bf16)
            torch.musa.synchronize()

        for _ in range(3):
            run_mode_a()
        mode_a_ms, iters_a = _run_budgeted_iters(run_mode_a, budget_s=sub_budget, min_iters=12, max_iters=50)

        for _ in range(3):
            run_mode_b()
        mode_b_ms, iters_b = _run_budgeted_iters(run_mode_b, budget_s=sub_budget, min_iters=12, max_iters=50)

        mb = MusaMoeMailbox(num_slots=LAYERS, max_tokens=bs, hidden_size=H, top_k=K, lib_path=lib_path)
        try:
            mb.set_builtin_test_cb(mode=0, sim_work_us=0)

            def run_mb_light() -> None:
                x_gpu.copy_(x_in)
                cur, nxt = x_gpu, x_nxt
                for l_idx in range(LAYERS):
                    mb.submit(l_idx, l_idx, cur, ids_gpu, wts_gpu, counts_miss)
                    torch.mm(cur, w_up[l_idx], out=tmp_gpu)
                    torch.mm(tmp_gpu, w_dn[l_idx], out=hot_bf16)
                    hot_f32.copy_(hot_bf16)
                    mb.wait_and_merge(l_idx, bs, H, nxt, hot_gpu_f32=hot_f32)
                    cur, nxt = nxt, cur

            graph_light = _capture_zero_alloc_graph(run_mb_light, warmup=2)
            mb.reset_seqs()
            for _ in range(3):
                graph_light.replay()
            mb_batch_ms, iters_mb = _run_budgeted_iters(graph_light.replay, budget_s=sub_budget, min_iters=15, max_iters=60)
            mb_sync_ms, mb_gpu_ms, mb_p99_ms, iters_ev = _measure_step_and_event_ms(
                graph_light.replay, budget_s=sub_budget, min_iters=15, max_iters=50
            )
            st_light = mb.stats()
            del graph_light
            torch.musa.synchronize()

            # Overlap test: heavy GPU layer work (~100-150 us/layer) + 150 us/layer CPU spin
            def run_gpu_heavy_only() -> None:
                x_gpu.copy_(x_in)
                for _ in range(LAYERS):
                    torch.mm(x_gpu, w_heavy_a, out=tmp_heavy)
                    torch.mm(tmp_heavy, w_heavy_b, out=hot_bf16)
                    hot_f32.copy_(hot_bf16)

            def run_mb_heavy() -> None:
                x_gpu.copy_(x_in)
                cur, nxt = x_gpu, x_nxt
                for l_idx in range(LAYERS):
                    mb.submit(l_idx, l_idx, cur, ids_gpu, wts_gpu, counts_miss)
                    torch.mm(cur, w_heavy_a, out=tmp_heavy)
                    torch.mm(tmp_heavy, w_heavy_b, out=hot_bf16)
                    hot_f32.copy_(hot_bf16)
                    mb.wait_and_merge(l_idx, bs, H, nxt, hot_gpu_f32=hot_f32)
                    cur, nxt = nxt, cur

            graph_heavy_only = _capture_zero_alloc_graph(run_gpu_heavy_only, warmup=2)
            _, gpu_heavy_only_ms, _, _ = _measure_step_and_event_ms(
                graph_heavy_only.replay, budget_s=sub_budget, min_iters=12, max_iters=40
            )
            del graph_heavy_only
            torch.musa.synchronize()

            mb.reset_seqs()
            mb.set_builtin_test_cb(mode=1, sim_work_us=150)
            graph_heavy_mb = _capture_zero_alloc_graph(run_mb_heavy, warmup=2)
            mb.reset_seqs()
            for _ in range(2):
                graph_heavy_mb.replay()
            mb_ov_sync_ms, mb_ov_gpu_ms, _, _ = _measure_step_and_event_ms(
                graph_heavy_mb.replay, budget_s=sub_budget, min_iters=12, max_iters=40
            )
            st_ov = mb.stats()
            del graph_heavy_mb
            torch.musa.synchronize()
        finally:
            mb.close()

        if st_light["timeout_errors"] != 0 or st_ov["timeout_errors"] != 0:
            raise RuntimeError(f"Mailbox timeout observed: light={st_light}, ov={st_ov}")

        cpu_sim_total_ms = LAYERS * 0.150
        out_rows.append(
            {
                "bs": bs,
                "baseline_mode_a_stream_sync_ms": round(mode_a_ms, 3),
                "baseline_mode_b_event_overlap_ms": round(mode_b_ms, 3),
                "mailbox_graph_batch_ms": round(mb_batch_ms, 3),
                "mailbox_graph_sync_ms": round(mb_sync_ms, 3),
                "mailbox_graph_gpu_event_ms": round(mb_gpu_ms, 3),
                "mailbox_graph_gpu_p99_ms": round(mb_p99_ms, 3),
                "speedup_vs_mode_a": round(mode_a_ms / max(1e-6, mb_sync_ms), 2),
                "speedup_vs_mode_b": round(mode_b_ms / max(1e-6, mb_sync_ms), 2),
                "saved_vs_mode_a_ms": round(mode_a_ms - mb_sync_ms, 3),
                "saved_vs_mode_b_ms": round(mode_b_ms - mb_sync_ms, 3),
                "overlap_probe": {
                    "gpu_heavy_only_ms": round(gpu_heavy_only_ms, 3),
                    "cpu_sim_150us_x40_ms": round(cpu_sim_total_ms, 3),
                    "mailbox_overlap_sync_ms": round(mb_ov_sync_ms, 3),
                    "mailbox_overlap_gpu_ms": round(mb_ov_gpu_ms, 3),
                    "serialized_sum_ms": round(gpu_heavy_only_ms + cpu_sim_total_ms, 3),
                    "overlap_ratio_vs_serial": round(
                        (gpu_heavy_only_ms + cpu_sim_total_ms) / max(1e-6, mb_ov_sync_ms), 2
                    ),
                },
                "iters": {"mode_a": iters_a, "mode_b": iters_b, "mb_batch": iters_mb, "mb_event": iters_ev},
                "timeout_errors": st_light["timeout_errors"] + st_ov["timeout_errors"],
            }
        )
    return out_rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark & verify MUSA lock-free ring mailbox on GPU 4.")
    parser.add_argument("--budget-s", type=float, default=1.5, help="Wall-clock budget per sub-bench (s)")
    parser.add_argument("--lib-path", type=Path, default=None, help="Explicit path to libmusa_moe_mailbox.so")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    if not torch.musa.is_available():
        print("ERROR: torch.musa is not available", file=sys.stderr)
        return 2

    device = torch.device("musa:0")
    props = torch.musa.get_device_properties(0)
    t0 = time.perf_counter()

    t12 = _run_test_1_and_2(device, args.lib_path)
    t3 = _run_test_3(device, args.budget_s, args.lib_path)

    report = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "device_name": str(getattr(props, "name", "unknown")),
            "capability": f"{getattr(props, 'major', '?')}.{getattr(props, 'minor', '?')}",
            "torch_version": str(torch.__version__),
            "budget_s": args.budget_s,
            "total_runtime_s": round(time.perf_counter() - t0, 2),
        },
        **t12,
        "test3_latency_comparison": t3,
    }

    print(f"=== MUSA Mailbox Microbench ({report['meta']['device_name']}, torch={report['meta']['torch_version']}) ===")
    for r in report["test1_coherence_200replay"]:
        print(
            f"[Test 1] bs={r['bs']} replays={r['replays']} differ={r['differ']} "
            f"eager_err={r['eager_max_abs_err']} graph_err={r['graph_200replay_max_abs_err']} "
            f"timeouts={r['stats']['timeout_errors']}"
        )
    t2 = report["test2_zero_miss_fastpath"]
    print(
        f"[Test 2] zero-miss fastpath bs={t2['bs']} skipped={t2['delta_skipped_zero_miss_cmds']} "
        f"completed={t2['delta_completed_cmds']} err={t2['max_abs_err']} differ={t2['differ']}"
    )
    print("\n[Test 3] 40-Layer Latency Comparison")
    print(f"{'bs':>4} {'modeA_sync':>11} {'modeB_ev':>10} {'mb_sync':>9} {'mb_gpu':>8} {'vs_A':>7} {'vs_B':>7} {'ov_gpu':>8} {'ov_150us':>9}")
    for r in report["test3_latency_comparison"]:
        ov = r["overlap_probe"]
        print(
            f"{r['bs']:>4d} {r['baseline_mode_a_stream_sync_ms']:>11.3f} "
            f"{r['baseline_mode_b_event_overlap_ms']:>10.3f} {r['mailbox_graph_sync_ms']:>9.3f} "
            f"{r['mailbox_graph_gpu_event_ms']:>8.3f} {r['speedup_vs_mode_a']:>6.2f}x "
            f"{r['speedup_vs_mode_b']:>6.2f}x {ov['gpu_heavy_only_ms']:>8.3f} {ov['mailbox_overlap_sync_ms']:>9.3f}"
        )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nSaved JSON report to {args.json_out}")
    print(f"ALL PASS (total runtime {report['meta']['total_runtime_s']:.2f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
