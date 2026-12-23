#!/usr/bin/env python3
"""Multi-GPU (4-rank) verification & Graph-98 benchmark for Regime-A fused LSA AllReduce + mHC.

Runs under S5000 GPUs 4-7 via MTHREADS_VISIBLE_DEVICES=4,5,6,7 with gloo host barriers so
torch.musa.graph capture never conflicts with MCCL_GRAPH_MIXING_SUPPORT=0.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import statistics
import sys
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qfnmx_lsa_fused import QfnmxLsaFusedClient  # noqa: E402


HS = 2560
HC = 4
K = HS * HC  # 10240
EPS = 1e-6
GRAPH_STEPS = 98
COLD_LAYERS = 48


def _parse_cpulist(spec: str) -> List[int]:
    cpus: List[int] = []
    for part in spec.strip().split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            cpus.extend(range(int(a), int(b) + 1))
        else:
            cpus.append(int(part))
    return cpus


def _pin_numa1_if_available(rank: int) -> None:
    try:
        path = "/sys/devices/system/node/node1/cpulist"
        if not os.path.exists(path):
            return
        with open(path, "r", encoding="utf-8") as f:
            n1 = set(_parse_cpulist(f.read()))
        allowed = sorted(os.sched_getaffinity(0) & n1)
        if len(allowed) >= 8:
            # Give each rank 4 contiguous allowed NUMA-1 cores when available
            chunk = max(1, len(allowed) // 4)
            sub = allowed[rank * chunk : (rank + 1) * chunk]
            if sub:
                os.sched_setaffinity(0, set(sub))
    except Exception:
        pass


def alloc_aligned_bf16(shape: Tuple[int, ...], device: str, align_bytes: int = 256, offset_bytes: int = 0) -> torch.Tensor:
    """Allocate a contiguous BF16 tensor with base ptr == (0 mod align_bytes) + offset_bytes."""
    numel = 1
    for d in shape:
        numel *= d
    pad_elems = (align_bytes + offset_bytes) // 2 + 16
    raw = torch.empty(numel + pad_elems, dtype=torch.bfloat16, device=device)
    ptr = raw.data_ptr()
    rem = ptr % align_bytes
    shift_bytes = (align_bytes - rem) % align_bytes + offset_bytes
    shift_elems = shift_bytes // 2
    view = raw[shift_elems : shift_elems + numel].view(*shape)
    assert (view.data_ptr() % align_bytes) == (offset_bytes % align_bytes)
    assert view.is_contiguous()
    return view


def make_ar_pattern(m: int, rank: int, pat_id: int, n_elems: Optional[int] = None) -> torch.Tensor:
    n = (m * HS) if n_elems is None else n_elems
    idx = torch.arange(n, dtype=torch.float32)
    if pat_id == 0:
        vals = 0.08 * float(rank + 1) + 0.03 * torch.sin(idx * 0.017 + rank * 0.7)
    else:
        vals = -0.06 * float(rank + 2) + 0.05 * torch.cos(idx * 0.013 - rank * 0.4)
    return vals.to(torch.bfloat16).view((m, HS) if n_elems is None else (n,))


def make_hc_tensors_cpu(m: int, pat_id: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    idx_k = torch.arange(K, dtype=torch.float32)
    rows = torch.arange(m, dtype=torch.float32).unsqueeze(1)
    if pat_id == 0:
        x_norm = (0.25 * torch.sin(idx_k.unsqueeze(0) * 0.009 + rows * 0.8) + 0.1).to(torch.bfloat16)
        residual = (0.35 * torch.cos(idx_k.unsqueeze(0) * 0.011 - rows * 0.5) - 0.05).to(torch.bfloat16)
        row_c = torch.arange(HC, dtype=torch.float32).unsqueeze(1)
        w_inj = (0.015 * torch.sin(idx_k.unsqueeze(0) * 0.007 + row_c * 1.1)).to(torch.bfloat16)
        w_norm = (0.12 * torch.cos(idx_k * 0.019)).to(torch.bfloat16)
    else:
        x_norm = (-0.22 * torch.cos(idx_k.unsqueeze(0) * 0.014 + rows * 0.6) - 0.12).to(torch.bfloat16)
        residual = (-0.30 * torch.sin(idx_k.unsqueeze(0) * 0.012 + rows * 0.9) + 0.08).to(torch.bfloat16)
        row_c = torch.arange(HC, dtype=torch.float32).unsqueeze(1)
        w_inj = (-0.018 * torch.cos(idx_k.unsqueeze(0) * 0.006 - row_c * 0.9)).to(torch.bfloat16)
        w_norm = (-0.15 * torch.sin(idx_k * 0.023)).to(torch.bfloat16)
    return x_norm, w_inj, residual, w_norm


def ref_ar_sum(m: int, nranks: int, pat_id: int, n_elems: Optional[int] = None) -> torch.Tensor:
    s = make_ar_pattern(m, 0, pat_id, n_elems=n_elems).float()
    for r in range(1, nranks):
        s = s + make_ar_pattern(m, r, pat_id, n_elems=n_elems).float()
    return s


def ref_fused_2way(m: int, nranks: int, pat_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
    ar = ref_ar_sum(m, nranks, pat_id).view(m, 1, HS)
    x_norm, w_inj, residual, _ = make_hc_tensors_cpu(m, pat_id)
    logits = (x_norm.float() @ w_inj.float().T) * 0.25
    gate = 2.0 * torch.sigmoid(logits).unsqueeze(-1)
    comb = residual.float().view(m, HC, HS) + ar * gate
    return comb.view(m, K), ar.view(m, HS)


def ref_fused_3way(m: int, nranks: int, pat_id: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    comb, ar = ref_fused_2way(m, nranks, pat_id)
    _, _, _, w_norm = make_hc_tensors_cpu(m, pat_id)
    cg = comb.view(m, HC, HS)
    var = cg.pow(2).mean(dim=-1, keepdim=True)
    inv_rms = torch.rsqrt(var + EPS)
    normed = (cg * inv_rms) * (1.0 + w_norm.float().view(1, HC, HS))
    return comb, normed.view(m, K), ar


def check_dual_metrics(
    tag: str,
    rank: int,
    out_a: torch.Tensor,
    out_b: torch.Tensor,
    ref_a: torch.Tensor,
    ref_b: torch.Tensor,
    *,
    max_abs_tol: float = 0.03,
    min_cos: float = 0.9999,
) -> Tuple[bool, dict]:
    a = out_a.detach().float().cpu().flatten()
    b = out_b.detach().float().cpu().flatten()
    ra = ref_a.detach().float().cpu().flatten()
    rb = ref_b.detach().float().cpu().flatten()

    max_abs = float(max((a - ra).abs().max().item(), (b - rb).abs().max().item()))
    cos_a = float(torch.nn.functional.cosine_similarity(a.unsqueeze(0), ra.unsqueeze(0)).item())
    cos_b = float(torch.nn.functional.cosine_similarity(b.unsqueeze(0), rb.unsqueeze(0)).item())
    min_c = min(cos_a, cos_b)
    diff_ref = float((ra - rb).abs().max().item())
    diff_out = float((a - b).abs().max().item())
    differ = diff_out > 1e-2 and diff_ref > 1e-2
    ok = (max_abs <= max_abs_tol) and (min_c >= min_cos) and differ
    info = {
        "max_abs": round(max_abs, 6),
        "min_cos": round(min_c, 7),
        "diff_out": round(diff_out, 5),
        "differ": bool(differ),
        "ok": bool(ok),
    }
    if not ok or rank == 0:
        print(
            f"  [verify {tag:<36s}] r={rank} max_abs={max_abs:.5f} cos={min_c:.7f} differ={differ} -> {'PASS' if ok else 'FAIL'}",
            flush=True,
        )
    return ok, info


def load_hc_fused_lib(hc_so_path: str):
    if not os.path.exists(hc_so_path):
        return None
    lib = ctypes.CDLL(hc_so_path)
    u64, i32 = ctypes.c_uint64, ctypes.c_int32
    lib.mp31_hc_inject_combine_run.restype = i32
    lib.mp31_hc_inject_combine_run.argtypes = [u64, u64, u64, u64, u64, u64, i32, i32, i32]
    return lib


def grouped_gemma_rmsnorm_torch(x: torch.Tensor, w_norm: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    m = int(x.shape[0])
    xg = x.float().view(m, HC, HS)
    var = xg.pow(2).mean(dim=-1, keepdim=True)
    normed = xg * torch.rsqrt(var + eps)
    return (normed * (1.0 + w_norm.float().view(1, HC, HS))).view(m, K).to(x.dtype)


def try_get_sgl_norm_fn():
    """Optionally locate SGLang's GroupedGemmaRMSNorm fast kernel if available in container."""
    try:
        from sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm import grouped_gemma_rmsnorm
        return grouped_gemma_rmsnorm
    except Exception:
        return None


def sync_iters_cpu(rank: int, pilot_ms: float, default_iters: int, min_iters: int, max_wall_sec: float = 1.5) -> int:
    if rank == 0:
        est_s = pilot_ms * 1e-3
        n = default_iters
        if est_s > 1e-9 and est_s * n > max_wall_sec:
            n = max(min_iters, int(max_wall_sec / est_s))
        if n & 1:
            n += 1
        t = torch.tensor([n], dtype=torch.int64)
    else:
        t = torch.zeros(1, dtype=torch.int64)
    dist.broadcast(t, src=0)
    return int(t.item())


def bench_graph_98(
    rank: int,
    nranks: int,
    name: str,
    fn,
    work_stream: torch.musa.Stream,
    *,
    warmup: int = 10,
    default_iters: int = 120,
) -> Dict[str, float]:
    dist.barrier()
    g = torch.musa.MUSAGraph()
    with torch.musa.stream(work_stream):
        for _ in range(3):
            fn()
        torch.musa.synchronize()
        with torch.musa.graph(g):
            for _ in range(GRAPH_STEPS):
                fn()
        torch.musa.synchronize()

    dist.barrier()
    e0 = torch.musa.Event(enable_timing=True)
    e1 = torch.musa.Event(enable_timing=True)
    with torch.musa.stream(work_stream):
        e0.record()
        for _ in range(4):
            g.replay()
        e1.record()
        torch.musa.synchronize()
    pilot_ms = float(e0.elapsed_time(e1)) / 4.0
    iters = sync_iters_cpu(rank, pilot_ms, default_iters=default_iters, min_iters=20, max_wall_sec=1.5)

    times_ms: List[float] = []
    dist.barrier()
    with torch.musa.stream(work_stream):
        for _ in range(warmup):
            g.replay()
        torch.musa.synchronize()
        dist.barrier()
        for _ in range(iters):
            e0.record()
            g.replay()
            e1.record()
            torch.musa.synchronize()
            times_ms.append(float(e0.elapsed_time(e1)))
    dist.barrier()

    per_call_us = sorted((t * 1000.0) / float(GRAPH_STEPS) for t in times_ms)
    med_us = float(statistics.median(per_call_us))
    min_us = float(per_call_us[0])
    p95_us = float(per_call_us[min(len(per_call_us) - 1, int(0.95 * len(per_call_us)))])
    graph_med_ms = float(statistics.median(times_ms))

    vec = torch.tensor([med_us, min_us, p95_us, graph_med_ms], dtype=torch.float64)
    gathered = [torch.zeros_like(vec) for _ in range(nranks)]
    dist.all_gather(gathered, vec)
    max_med_us = max(float(v[0].item()) for v in gathered)
    max_min_us = max(float(v[1].item()) for v in gathered)
    max_p95_us = max(float(v[2].item()) for v in gathered)
    max_graph_ms = max(float(v[3].item()) for v in gathered)
    if rank == 0:
        print(
            f"  [graph98 {name:<28s}] rank_max_med={max_med_us:6.2f} us/call "
            f"(min={max_min_us:6.2f}, p95={max_p95_us:6.2f}, graph={max_graph_ms:5.3f} ms, iters={iters})",
            flush=True,
        )
    return {
        "median_us": round(max_med_us, 3),
        "min_us": round(max_min_us, 3),
        "p95_us": round(max_p95_us, 3),
        "graph98_ms": round(max_graph_ms, 4),
        "iters": iters,
    }


def run_worker(rank: int, args: argparse.Namespace) -> int:
    _pin_numa1_if_available(rank)
    torch.musa.set_device(rank)
    device = f"musa:{rank}"
    dist.init_process_group(backend="gloo", rank=rank, world_size=args.nranks)

    client = QfnmxLsaFusedClient(args.so)
    hc_lib = load_hc_fused_lib(args.hc_so)
    sgl_norm_fn = try_get_sgl_norm_fn()

    uid_sz = client.unique_id_size()
    if rank == 0:
        uid_bytes = client.get_unique_id()
        uid_t = torch.tensor(list(uid_bytes), dtype=torch.uint8)
    else:
        uid_t = torch.zeros(uid_sz, dtype=torch.uint8)
    dist.broadcast(uid_t, src=0)
    rc = client.init(rank, args.nranks, bytes(uid_t.tolist()))
    if rc != 0:
        print(f"[rank {rank}] qfnmx_lsa_init failed rc={rc}", flush=True)
        dist.destroy_process_group()
        return 2

    if rank == 0:
        print(
            f"[rank 0] LSA init OK nranks={args.nranks} fused_max_m={client.fused_hc_max_m()} "
            f"hc_lib={'yes' if hc_lib else 'no'} sgl_norm={'yes' if sgl_norm_fn else 'no'}",
            flush=True,
        )

    work_stream = torch.musa.Stream()
    all_ok = True
    report: Dict[str, object] = {
        "nranks": args.nranks,
        "graph_steps": GRAPH_STEPS,
        "cold_layers": COLD_LAYERS,
        "abi_gates": {},
        "regimes_abc": {},
        "fused_2way": {},
        "fused_3way": {},
        "bench_hot_cache": {},
        "bench_cold_48layer": {},
    }

    with torch.musa.stream(work_stream):
        st_ptr = lambda: int(torch.musa.current_stream().musa_stream)

        # ------------------------------------------------------------------
        # Suite 1: ABI Guardrail Gates
        # ------------------------------------------------------------------
        in_ok = alloc_aligned_bf16((2, HS), device, 256)
        xn_ok = alloc_aligned_bf16((2, K), device, 16)
        wi_ok = alloc_aligned_bf16((HC, K), device, 16)
        res_ok = alloc_aligned_bf16((2, K), device, 16)
        out_ok = alloc_aligned_bf16((2, K), device, 16)
        in_unaligned = alloc_aligned_bf16((1, HS), device, 256, offset_bytes=16)

        abi_checks = {
            "m0": client.lib.qfnmx_lsa_allreduce_hc_combine_bf16(
                st_ptr(), in_ok.data_ptr(), xn_ok.data_ptr(), wi_ok.data_ptr(), res_ok.data_ptr(), out_ok.data_ptr(), 0, 0, HS, HC, 0
            ) == -2,
            "m3": client.lib.qfnmx_lsa_allreduce_hc_combine_bf16(
                st_ptr(), in_ok.data_ptr(), xn_ok.data_ptr(), wi_ok.data_ptr(), res_ok.data_ptr(), out_ok.data_ptr(), 0, 3, HS, HC, 0
            ) == -2,
            "hs2048": client.lib.qfnmx_lsa_allreduce_hc_combine_bf16(
                st_ptr(), in_ok.data_ptr(), xn_ok.data_ptr(), wi_ok.data_ptr(), res_ok.data_ptr(), out_ok.data_ptr(), 0, 1, 2048, HC, 0
            ) == -2,
            "hc2": client.lib.qfnmx_lsa_allreduce_hc_combine_bf16(
                st_ptr(), in_ok.data_ptr(), xn_ok.data_ptr(), wi_ok.data_ptr(), res_ok.data_ptr(), out_ok.data_ptr(), 0, 1, HS, 2, 0
            ) == -2,
            "flags3": client.lib.qfnmx_lsa_allreduce_hc_combine_bf16(
                st_ptr(), in_ok.data_ptr(), xn_ok.data_ptr(), wi_ok.data_ptr(), res_ok.data_ptr(), out_ok.data_ptr(), 0, 1, HS, HC, 3
            ) == -2,
            "in_unaligned_16": client.lib.qfnmx_lsa_allreduce_hc_combine_bf16(
                st_ptr(), in_unaligned.data_ptr(), xn_ok.data_ptr(), wi_ok.data_ptr(), res_ok.data_ptr(), out_ok.data_ptr(), 0, 1, HS, HC, 0
            ) == -2,
        }
        report["abi_gates"] = abi_checks
        for k, v in abi_checks.items():
            all_ok &= bool(v)
        if rank == 0:
            print(f"[Suite 1 ABI gates] {abi_checks}", flush=True)
        dist.barrier()

        # ------------------------------------------------------------------
        # Suite 2: Existing Regimes A/B/C Zero-Regression Dual Parity
        # ------------------------------------------------------------------
        for n_bytes in (5120, 10240, 20480, 65536, 245760, 5146, 65550):
            n_elems = n_bytes // 2
            inp = alloc_aligned_bf16((n_elems,), device, 256)
            out = alloc_aligned_bf16((n_elems,), device, 256)

            inp.copy_(make_ar_pattern(1, rank, 0, n_elems=n_elems).to(device))
            assert client.allreduce_bf16(st_ptr(), inp.data_ptr(), out.data_ptr(), n_elems) == 0
            out_a = out.clone()
            torch.musa.synchronize()
            dist.barrier()

            inp.copy_(make_ar_pattern(1, rank, 1, n_elems=n_elems).to(device))
            assert client.allreduce_bf16(st_ptr(), inp.data_ptr(), out.data_ptr(), n_elems) == 0
            out_b = out.clone()
            torch.musa.synchronize()
            dist.barrier()

            ok, info = check_dual_metrics(
                f"abc_{n_bytes}B",
                rank,
                out_a,
                out_b,
                ref_ar_sum(1, args.nranks, 0, n_elems=n_elems),
                ref_ar_sum(1, args.nranks, 1, n_elems=n_elems),
            )
            all_ok &= ok
            report["regimes_abc"][f"{n_bytes}B"] = info

        # ------------------------------------------------------------------
        # Suite 3: 2-Way Fused Parity, In-Place, 200-Round Burst & Graph-98 Dual Replay
        # ------------------------------------------------------------------
        for m in (1, 2):
            for flags in (0, 1, 2):
                inp = alloc_aligned_bf16((m, HS), device, 256)
                out_ar = alloc_aligned_bf16((m, HS), device, 256)
                xn = alloc_aligned_bf16((m, K), device, 16)
                wi = alloc_aligned_bf16((HC, K), device, 16)
                res = alloc_aligned_bf16((m, K), device, 16)
                out = alloc_aligned_bf16((m, K), device, 16)

                outs: List[torch.Tensor] = []
                ars: List[torch.Tensor] = []
                for pat in (0, 1):
                    inp.copy_(make_ar_pattern(m, rank, pat).to(device))
                    x0, w0, r0, _ = make_hc_tensors_cpu(m, pat)
                    xn.copy_(x0.to(device))
                    wi.copy_(w0.to(device))
                    res.copy_(r0.to(device))
                    out.zero_()
                    out_ar.zero_()
                    r_call = client.allreduce_hc_combine_bf16(
                        st_ptr(), inp, xn, wi, res, out, out_ar=out_ar, flags=flags
                    )
                    assert r_call == 0, f"fused 2way rc={r_call}"
                    torch.musa.synchronize()
                    dist.barrier()
                    outs.append(out.clone())
                    ars.append(out_ar.clone())

                ref0, ar0 = ref_fused_2way(m, args.nranks, 0)
                ref1, ar1 = ref_fused_2way(m, args.nranks, 1)
                ok_out, info_out = check_dual_metrics(f"2way_M{m}_f{flags}_out", rank, outs[0], outs[1], ref0, ref1)
                ok_ar, info_ar = check_dual_metrics(f"2way_M{m}_f{flags}_ar", rank, ars[0], ars[1], ar0, ar1)
                all_ok &= ok_out and ok_ar
                report["fused_2way"][f"M{m}_f{flags}"] = {"out": info_out, "ar": info_ar}

            # Pre-allocate pattern tensors on GPU once before burst & graph tests
            pats_gpu = {}
            for pat in (0, 1):
                x_c, w_c, r_c, _ = make_hc_tensors_cpu(m, pat)
                pats_gpu[pat] = (
                    make_ar_pattern(m, rank, pat).to(device),
                    x_c.to(device),
                    w_c.to(device),
                    r_c.to(device),
                )

            # In-place (out == residual), 200-round burst, and 98-step MUSAGraph dual replay for flags=0
            inp = alloc_aligned_bf16((m, HS), device, 256)
            xn = alloc_aligned_bf16((m, K), device, 16)
            wi = alloc_aligned_bf16((HC, K), device, 16)
            res = alloc_aligned_bf16((m, K), device, 16)
            if rank == 0:
                print(f"  [stage] M={m} burst200 start", flush=True)

            res_b0 = None
            for r_step in range(200):
                pat = r_step & 1
                a_g, x_g, w_g, r_g = pats_gpu[pat]
                inp.copy_(a_g)
                xn.copy_(x_g)
                wi.copy_(w_g)
                res.copy_(r_g)
                assert client.allreduce_hc_combine_bf16(st_ptr(), inp, xn, wi, res, res, flags=0) == 0
                if r_step == 198:
                    torch.musa.synchronize()
                    res_b0 = res.clone()
            torch.musa.synchronize()
            dist.barrier()
            ref0, _ = ref_fused_2way(m, args.nranks, 0)
            ref1, _ = ref_fused_2way(m, args.nranks, 1)
            ok_burst, info_burst = check_dual_metrics(
                f"2way_M{m}_burst200_inplace", rank, res_b0, res, ref0, ref1
            )
            all_ok &= ok_burst
            report["fused_2way"][f"M{m}_burst200_inplace"] = info_burst

            # Graph-98 capture & dual replay
            if rank == 0:
                print(f"  [stage] M={m} 2way graph98 capture start", flush=True)
            out_g = alloc_aligned_bf16((m, K), device, 16)
            g2 = torch.musa.MUSAGraph()
            for _ in range(3):
                assert client.allreduce_hc_combine_bf16(st_ptr(), inp, xn, wi, res, out_g, flags=0) == 0
            torch.musa.synchronize()
            dist.barrier()
            with torch.musa.graph(g2):
                for _ in range(GRAPH_STEPS):
                    assert client.allreduce_hc_combine_bf16(
                        int(torch.musa.current_stream().musa_stream), inp, xn, wi, res, out_g, flags=0
                    ) == 0
            torch.musa.synchronize()
            dist.barrier()

            g_outs: List[torch.Tensor] = []
            for pat in (0, 1):
                a_g, x_g, w_g, r_g = pats_gpu[pat]
                inp.copy_(a_g)
                xn.copy_(x_g)
                wi.copy_(w_g)
                res.copy_(r_g)
                out_g.zero_()
                g2.replay()
                torch.musa.synchronize()
                dist.barrier()
                g_outs.append(out_g.clone())
            ok_g, info_g = check_dual_metrics(
                f"2way_M{m}_graph98_dual",
                rank,
                g_outs[0],
                g_outs[1],
                ref_fused_2way(m, args.nranks, 0)[0],
                ref_fused_2way(m, args.nranks, 1)[0],
            )
            all_ok &= ok_g
            report["fused_2way"][f"M{m}_graph98_dual"] = info_g

        # ------------------------------------------------------------------
        # Suite 4: 3-Way Fused Parity, 200-Round Burst & Graph-98 Dual Replay
        # ------------------------------------------------------------------
        for m in (1, 2):
            inp = alloc_aligned_bf16((m, HS), device, 256)
            out_ar = alloc_aligned_bf16((m, HS), device, 256)
            xn = alloc_aligned_bf16((m, K), device, 16)
            wi = alloc_aligned_bf16((HC, K), device, 16)
            res = alloc_aligned_bf16((m, K), device, 16)
            wn = alloc_aligned_bf16((K,), device, 16)
            out = alloc_aligned_bf16((m, K), device, 16)
            out_n = alloc_aligned_bf16((m, K), device, 16)

            outs_c: List[torch.Tensor] = []
            outs_n: List[torch.Tensor] = []
            for pat in (0, 1):
                inp.copy_(make_ar_pattern(m, rank, pat).to(device))
                x0, w0, r0, wn0 = make_hc_tensors_cpu(m, pat)
                xn.copy_(x0.to(device))
                wi.copy_(w0.to(device))
                res.copy_(r0.to(device))
                wn.copy_(wn0.to(device))
                out.zero_()
                out_n.zero_()
                r_call = client.allreduce_hc_combine_norm_bf16(
                    st_ptr(), inp, xn, wi, res, wn, out, out_n, out_ar=out_ar, eps=EPS, flags=0
                )
                assert r_call == 0, f"fused 3way rc={r_call}"
                torch.musa.synchronize()
                dist.barrier()
                outs_c.append(out.clone())
                outs_n.append(out_n.clone())

            c0, n0, _ = ref_fused_3way(m, args.nranks, 0)
            c1, n1, _ = ref_fused_3way(m, args.nranks, 1)
            ok_c, info_c = check_dual_metrics(f"3way_M{m}_f0_comb", rank, outs_c[0], outs_c[1], c0, c1)
            ok_n, info_n = check_dual_metrics(f"3way_M{m}_f0_normed", rank, outs_n[0], outs_n[1], n0, n1)
            all_ok &= ok_c and ok_n
            report["fused_3way"][f"M{m}_f0"] = {"comb": info_c, "normed": info_n}

            pats3_gpu = {}
            for pat in (0, 1):
                x_c, w_c, r_c, wn_c = make_hc_tensors_cpu(m, pat)
                pats3_gpu[pat] = (
                    make_ar_pattern(m, rank, pat).to(device),
                    x_c.to(device),
                    w_c.to(device),
                    r_c.to(device),
                    wn_c.to(device),
                )

            # 200-round burst + Graph-98 dual replay
            if rank == 0:
                print(f"  [stage] 3way M={m} burst200 start", flush=True)
            for r_step in range(200):
                pat = r_step & 1
                a_g, x_g, w_g, r_g, wn_g = pats3_gpu[pat]
                inp.copy_(a_g)
                xn.copy_(x_g)
                wi.copy_(w_g)
                res.copy_(r_g)
                wn.copy_(wn_g)
                assert client.allreduce_hc_combine_norm_bf16(
                    st_ptr(), inp, xn, wi, res, wn, out, out_n, eps=EPS, flags=0
                ) == 0
            torch.musa.synchronize()
            dist.barrier()

            g3 = torch.musa.MUSAGraph()
            for _ in range(3):
                assert client.allreduce_hc_combine_norm_bf16(
                    st_ptr(), inp, xn, wi, res, wn, out, out_n, eps=EPS, flags=0
                ) == 0
            torch.musa.synchronize()
            dist.barrier()
            with torch.musa.graph(g3):
                for _ in range(GRAPH_STEPS):
                    assert client.allreduce_hc_combine_norm_bf16(
                        int(torch.musa.current_stream().musa_stream),
                        inp, xn, wi, res, wn, out, out_n, eps=EPS, flags=0,
                    ) == 0
            torch.musa.synchronize()
            dist.barrier()

            g3_c, g3_n = [], []
            for pat in (0, 1):
                a_g, x_g, w_g, r_g, wn_g = pats3_gpu[pat]
                inp.copy_(a_g)
                xn.copy_(x_g)
                wi.copy_(w_g)
                res.copy_(r_g)
                wn.copy_(wn_g)
                out.zero_()
                out_n.zero_()
                g3.replay()
                torch.musa.synchronize()
                dist.barrier()
                g3_c.append(out.clone())
                g3_n.append(out_n.clone())
            ok_g3c, info_g3c = check_dual_metrics(f"3way_M{m}_graph98_comb", rank, g3_c[0], g3_c[1], c0, c1)
            ok_g3n, info_g3n = check_dual_metrics(f"3way_M{m}_graph98_normed", rank, g3_n[0], g3_n[1], n0, n1)
            all_ok &= ok_g3c and ok_g3n
            report["fused_3way"][f"M{m}_graph98_dual"] = {"comb": info_g3c, "normed": info_g3n}

        # ------------------------------------------------------------------
        # Suite 5: Graph-98 Latency Benchmarks (hot_cache & cold_48layer)
        # ------------------------------------------------------------------
        # 5A: Pure LSA AllReduce baseline across Regimes A/B (zero regression check)
        for m in (1, 2, 4, 8):
            inp = alloc_aligned_bf16((m, HS), device, 256)
            out = alloc_aligned_bf16((m, HS), device, 256)
            inp.copy_(make_ar_pattern(m, rank, 0).to(device))
            n_elems = m * HS

            def _run_lsa(inp_=inp, out_=out, n_=n_elems):
                assert client.allreduce_bf16(
                    int(torch.musa.current_stream().musa_stream), inp_.data_ptr(), out_.data_ptr(), n_
                ) == 0

            report["bench_hot_cache"][f"lsa_only_M{m}"] = bench_graph_98(
                rank, args.nranks, f"hot_lsa_only_M{m}", _run_lsa, work_stream
            )

        # 5B: Regime A (M=1, 2) Hot-Cache & Cold-48-Layer Head-to-Head
        for m in (1, 2):
            inp = alloc_aligned_bf16((m, HS), device, 256)
            ar_buf = alloc_aligned_bf16((m, HS), device, 256)
            xn = alloc_aligned_bf16((m, K), device, 16)
            res = alloc_aligned_bf16((m, K), device, 16)
            out = alloc_aligned_bf16((m, K), device, 16)
            out_n = alloc_aligned_bf16((m, K), device, 16)
            wi_hot = alloc_aligned_bf16((HC, K), device, 16)
            wn_hot = alloc_aligned_bf16((K,), device, 16)

            inp.copy_(make_ar_pattern(m, rank, 0).to(device))
            ar_buf.copy_(inp)
            x0, w0, r0, wn0 = make_hc_tensors_cpu(m, 0)
            xn.copy_(x0.to(device))
            wi_hot.copy_(w0.to(device))
            res.copy_(r0.to(device))
            wn_hot.copy_(wn0.to(device))

            # Cold banks (48 distinct weight sets)
            wi_bank = [alloc_aligned_bf16((HC, K), device, 16) for _ in range(COLD_LAYERS)]
            wn_bank = [alloc_aligned_bf16((K,), device, 16) for _ in range(COLD_LAYERS)]
            for l in range(COLD_LAYERS):
                wi_bank[l].copy_(wi_hot)
                wn_bank[l].copy_(wn_hot)
            step_idx = [0]

            if hc_lib is not None:
                def _hc_only(m_=m, wi_=wi_hot):
                    assert hc_lib.mp31_hc_inject_combine_run(
                        int(torch.musa.current_stream().musa_stream),
                        xn.data_ptr(), wi_.data_ptr(), res.data_ptr(), ar_buf.data_ptr(), out.data_ptr(), m_, HS, HC
                    ) == 0

                def _unfused_2(m_=m, n_=m * HS, wi_=wi_hot):
                    st = int(torch.musa.current_stream().musa_stream)
                    assert client.allreduce_bf16(st, inp.data_ptr(), ar_buf.data_ptr(), n_) == 0
                    assert hc_lib.mp31_hc_inject_combine_run(
                        st, xn.data_ptr(), wi_.data_ptr(), res.data_ptr(), ar_buf.data_ptr(), out.data_ptr(), m_, HS, HC
                    ) == 0

                report["bench_hot_cache"][f"hc_combine_only_M{m}"] = bench_graph_98(
                    rank, args.nranks, f"hot_hc_only_M{m}", _hc_only, work_stream
                )
                report["bench_hot_cache"][f"unfused_2way_M{m}"] = bench_graph_98(
                    rank, args.nranks, f"hot_unfused_2way_M{m}", _unfused_2, work_stream
                )

                def _unfused_3_torch(m_=m, n_=m * HS, wi_=wi_hot, wn_=wn_hot):
                    st = int(torch.musa.current_stream().musa_stream)
                    assert client.allreduce_bf16(st, inp.data_ptr(), ar_buf.data_ptr(), n_) == 0
                    assert hc_lib.mp31_hc_inject_combine_run(
                        st, xn.data_ptr(), wi_.data_ptr(), res.data_ptr(), ar_buf.data_ptr(), out.data_ptr(), m_, HS, HC
                    ) == 0
                    _ = grouped_gemma_rmsnorm_torch(out, wn_, EPS)

                report["bench_hot_cache"][f"unfused_3way_torch_M{m}"] = bench_graph_98(
                    rank, args.nranks, f"hot_unfused_3w_tor_M{m}", _unfused_3_torch, work_stream
                )
                if sgl_norm_fn is not None:
                    def _unfused_3_sgl(m_=m, n_=m * HS, wi_=wi_hot, wn_=wn_hot):
                        st = int(torch.musa.current_stream().musa_stream)
                        assert client.allreduce_bf16(st, inp.data_ptr(), ar_buf.data_ptr(), n_) == 0
                        assert hc_lib.mp31_hc_inject_combine_run(
                            st, xn.data_ptr(), wi_.data_ptr(), res.data_ptr(), ar_buf.data_ptr(), out.data_ptr(), m_, HS, HC
                        ) == 0
                        _ = sgl_norm_fn(out, wn_, HS, EPS)

                    report["bench_hot_cache"][f"unfused_3way_sgl_M{m}"] = bench_graph_98(
                        rank, args.nranks, f"hot_unfused_3w_sgl_M{m}", _unfused_3_sgl, work_stream
                    )

            for flg in (0, 1, 2):
                def _fused_2(flg_=flg):
                    assert client.allreduce_hc_combine_bf16(
                        int(torch.musa.current_stream().musa_stream),
                        inp, xn, wi_hot, res, out, flags=flg_,
                    ) == 0

                report["bench_hot_cache"][f"fused_2way_f{flg}_M{m}"] = bench_graph_98(
                    rank, args.nranks, f"hot_fused_2w_f{flg}_M{m}", _fused_2, work_stream
                )

            def _fused_3():
                assert client.allreduce_hc_combine_norm_bf16(
                    int(torch.musa.current_stream().musa_stream),
                    inp, xn, wi_hot, res, wn_hot, out, out_n, eps=EPS, flags=0,
                ) == 0

            report["bench_hot_cache"][f"fused_3way_f0_M{m}"] = bench_graph_98(
                rank, args.nranks, f"hot_fused_3w_f0_M{m}", _fused_3, work_stream
            )

            # Cold 48-layer weight rotation (note: inside graph capture, step_idx cycles 0..97 across
            # the 98 captured calls so each call bakes a distinct layer weight pointer!)
            def _next_wi():
                i = step_idx[0] % COLD_LAYERS
                step_idx[0] += 1
                return wi_bank[i]

            if hc_lib is not None:
                step_idx[0] = 0
                def _cold_unfused_2(m_=m, n_=m * HS):
                    wi_ = wi_bank[step_idx[0] % COLD_LAYERS]
                    step_idx[0] += 1
                    st = int(torch.musa.current_stream().musa_stream)
                    assert client.allreduce_bf16(st, inp.data_ptr(), ar_buf.data_ptr(), n_) == 0
                    assert hc_lib.mp31_hc_inject_combine_run(
                        st, xn.data_ptr(), wi_.data_ptr(), res.data_ptr(), ar_buf.data_ptr(), out.data_ptr(), m_, HS, HC
                    ) == 0

                report["bench_cold_48layer"][f"unfused_2way_M{m}"] = bench_graph_98(
                    rank, args.nranks, f"cold_unfused_2way_M{m}", _cold_unfused_2, work_stream
                )

            step_idx[0] = 0
            def _cold_fused_2():
                wi_ = wi_bank[step_idx[0] % COLD_LAYERS]
                step_idx[0] += 1
                assert client.allreduce_hc_combine_bf16(
                    int(torch.musa.current_stream().musa_stream),
                    inp, xn, wi_, res, out, flags=0,
                ) == 0

            report["bench_cold_48layer"][f"fused_2way_f0_M{m}"] = bench_graph_98(
                rank, args.nranks, f"cold_fused_2w_f0_M{m}", _cold_fused_2, work_stream
            )

            step_idx[0] = 0
            def _cold_fused_3():
                idx = step_idx[0] % COLD_LAYERS
                step_idx[0] += 1
                assert client.allreduce_hc_combine_norm_bf16(
                    int(torch.musa.current_stream().musa_stream),
                    inp, xn, wi_bank[idx], res, wn_bank[idx], out, out_n, eps=EPS, flags=0,
                ) == 0

            report["bench_cold_48layer"][f"fused_3way_f0_M{m}"] = bench_graph_98(
                rank, args.nranks, f"cold_fused_3w_f0_M{m}", _cold_fused_3, work_stream
            )

    client.destroy()
    ok_tensor = torch.tensor([1 if all_ok else 0], dtype=torch.int32)
    dist.all_reduce(ok_tensor, op=dist.ReduceOp.MIN)
    global_ok = int(ok_tensor.item()) == 1
    report["all_ok"] = global_ok

    if rank == 0:
        print(f"\n[SUMMARY] ALL_TESTS_PASSED={global_ok}", flush=True)
        if args.out_json:
            os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
            with open(args.out_json, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, sort_keys=True)
            print(f"[SUMMARY] wrote {args.out_json}", flush=True)

    dist.destroy_process_group()
    return 0 if global_ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", default="/h/probe/route_a_p4/libqfnmx_lsa_ar_p4.so")
    ap.add_argument("--hc-so", default="/h/musa52_so/libmp31_hc_fused.so")
    ap.add_argument("--nranks", type=int, default=4)
    ap.add_argument("--master-port", type=int, default=29547)
    ap.add_argument("--out-json", default="")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--rank", type=int, default=0)
    args = ap.parse_args()

    if args.worker:
        return run_worker(args.rank, args)

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(args.master_port)
    os.environ["WORLD_SIZE"] = str(args.nranks)

    import subprocess

    procs = []
    for r in range(args.nranks):
        env = os.environ.copy()
        env["RANK"] = str(r)
        env["LOCAL_RANK"] = str(r)
        cmd = [
            sys.executable,
            "-u",
            os.path.abspath(__file__),
            "--worker",
            "--rank",
            str(r),
            "--nranks",
            str(args.nranks),
            "--so",
            args.so,
            "--hc-so",
            args.hc_so,
            "--master-port",
            str(args.master_port),
        ]
        if args.out_json and r == 0:
            cmd.extend(["--out-json", args.out_json])
        procs.append(subprocess.Popen(cmd, env=env))

    rcs = [p.wait() for p in procs]
    print(f"[LAUNCHER] rank exit codes: {rcs}", flush=True)
    return 0 if all(c == 0 for c in rcs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
