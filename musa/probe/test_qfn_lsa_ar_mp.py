#!/usr/bin/env python3
"""Multi-process verification & benchmark for libqfnmx_lsa_ar.so inside PyTorch + MCCL + torch.musa.graph."""
import argparse
import ctypes
import os
import subprocess
import sys
import time
import torch
import torch.distributed as dist


def make_pattern(n_elems: int, rank: int, pat_id: int, device: str) -> torch.Tensor:
    idx = torch.arange(n_elems, dtype=torch.float32)
    if pat_id == 0:
        vals = float(rank + 1) + 0.25 * (idx % 17)
    else:
        vals = float(10 + rank * 3) - 0.5 * (idx % 13)
    return vals.to(torch.bfloat16).to(device)


def ref_sum(n_elems: int, nranks: int, pat_id: int) -> torch.Tensor:
    idx = torch.arange(n_elems, dtype=torch.float32)
    s = torch.zeros(n_elems, dtype=torch.float32)
    for r in range(nranks):
        if pat_id == 0:
            s += float(r + 1) + 0.25 * (idx % 17)
        else:
            s += float(10 + r * 3) - 0.5 * (idx % 13)
    return s


def verify_dual(tag: str, rank: int, nranks: int, out_a: torch.Tensor, out_b: torch.Tensor) -> bool:
    n = out_a.numel()
    a = out_a.detach().float().cpu()
    b = out_b.detach().float().cpu()
    ra = ref_sum(n, nranks, 0)
    rb = ref_sum(n, nranks, 1)
    ea = (a - ra).abs()
    eb = (b - rb).abs()
    max_abs = float(max(ea.max().item(), eb.max().item()))
    rel_a = (ea / ra.abs().clamp(min=1e-6)).max().item()
    rel_b = (eb / rb.abs().clamp(min=1e-6)).max().item()
    max_rel = float(max(rel_a, rel_b))
    mask = (ra - rb).abs() > 1e-3
    exp_cnt = int(mask.sum().item())
    diff_cnt = int(((a - b).abs()[mask] > 1e-3).sum().item())
    ok = (max_rel < 1e-3) and (diff_cnt == exp_cnt)
    if not ok or rank == 0:
        print(
            f"  [verify {tag:<24s}] rank={rank} max_abs={max_abs:.3e} "
            f"max_rel={max_rel:.3e} changed={diff_cnt}/{exp_cnt} -> {'PASS' if ok else 'FAIL'}",
            flush=True,
        )
    return ok


def sync_iters(rank: int, device: str, pilot_ms: float, default_iters: int, min_iters: int, max_wall_sec: float = 2.0) -> int:
    if rank == 0:
        est_s = (pilot_ms * 1e-3)
        n = default_iters
        if est_s > 1e-9 and est_s * n > max_wall_sec:
            n = max(min_iters, int(max_wall_sec / est_s))
        if n & 1:
            n += 1
        t = torch.tensor([n], dtype=torch.int64, device=device)
    else:
        t = torch.zeros(1, dtype=torch.int64, device=device)
    dist.broadcast(t, src=0)
    return int(t.item())


def run_worker(rank: int, nranks: int, so_path: str) -> int:
    torch.musa.set_device(rank)
    device = f"musa:{rank}"
    dist.init_process_group(backend="mccl", rank=rank, world_size=nranks)

    lib = ctypes.CDLL(so_path)
    U, I32, VP = ctypes.c_uint64, ctypes.c_int32, ctypes.c_void_p
    lib.qfnmx_lsa_unique_id_size.restype = I32
    lib.qfnmx_lsa_get_unique_id.restype = I32
    lib.qfnmx_lsa_get_unique_id.argtypes = [VP]
    lib.qfnmx_lsa_init.restype = I32
    lib.qfnmx_lsa_init.argtypes = [I32, I32, VP]
    lib.qfnmx_lsa_allreduce_bf16.restype = I32
    lib.qfnmx_lsa_allreduce_bf16.argtypes = [U, U, U, I32]
    lib.qfnmx_lsa_destroy.restype = I32

    uid_sz = lib.qfnmx_lsa_unique_id_size()
    uid_raw = (ctypes.c_ubyte * uid_sz)()
    if rank == 0:
        rc = lib.qfnmx_lsa_get_unique_id(ctypes.byref(uid_raw))
        assert rc == 0, f"get_unique_id failed {rc}"
        uid_t = torch.tensor(list(uid_raw), dtype=torch.uint8, device=device)
    else:
        uid_t = torch.zeros(uid_sz, dtype=torch.uint8, device=device)
    dist.broadcast(uid_t, src=0)
    uid_bytes = bytes(uid_t.cpu().tolist())
    uid_arg = (ctypes.c_ubyte * uid_sz).from_buffer_copy(uid_bytes)
    rc = lib.qfnmx_lsa_init(rank, nranks, ctypes.byref(uid_arg))
    if rc != 0:
        print(f"[rank {rank}] qfnmx_lsa_init FAILED rc={rc}", flush=True)
        dist.destroy_process_group()
        return 2
    if rank == 0:
        print(f"[rank 0] qfnmx_lsa_init OK (nranks={nranks}, uid_sz={uid_sz})", flush=True)

    work_stream = torch.musa.Stream()
    e0 = torch.musa.Event(enable_timing=True)
    e1 = torch.musa.Event(enable_timing=True)
    all_ok = True

    def lsa_call(inp: torch.Tensor, out: torch.Tensor):
        st = torch.musa.current_stream().musa_stream
        r = lib.qfnmx_lsa_allreduce_bf16(st, inp.data_ptr(), out.data_ptr(), inp.numel())
        assert r == 0, f"qfnmx_lsa_allreduce_bf16 rc={r}"

    # 1. Verify in-place eager for all target sizes
    verify_sizes_b = [5120, 10240, 20480, 40960, 61440]
    with torch.musa.stream(work_stream):
        for n_bytes in verify_sizes_b:
            n_elems = n_bytes // 2
            buf = torch.empty(n_elems, dtype=torch.bfloat16, device=device)
            pa = make_pattern(n_elems, rank, 0, device)
            pb = make_pattern(n_elems, rank, 1, device)
            buf.copy_(pa)
            lsa_call(buf, buf)
            out_a = buf.clone()
            torch.musa.synchronize()
            dist.barrier()

            buf.copy_(pb)
            lsa_call(buf, buf)
            out_b = buf.clone()
            torch.musa.synchronize()
            dist.barrier()

            all_ok &= verify_dual(f"eager_inplace_{n_bytes}B", rank, nranks, out_a, out_b)

        # 2. Mixed-bs interleaving (bs=1 -> bs=4 -> bs=2 -> bs=8 -> bs=1) inside ONE MUSA Graph
        mix_elems = [2560, 10240, 5120, 20480, 2560]
        mix_bufs = [torch.empty(n, dtype=torch.bfloat16, device=device) for n in mix_elems]
        for idx, n in enumerate(mix_elems):
            mix_bufs[idx].copy_(make_pattern(n, rank, 0, device))
            lsa_call(mix_bufs[idx], mix_bufs[idx])
        torch.musa.synchronize()
        dist.barrier()

        g_mix = torch.musa.MUSAGraph()
        with torch.musa.graph(g_mix, stream=work_stream):
            for b in mix_bufs:
                lsa_call(b, b)
        torch.musa.synchronize()
        dist.barrier()

        outs_mix = {0: [], 1: []}
        for pat in (0, 1):
            for idx, n in enumerate(mix_elems):
                mix_bufs[idx].copy_(make_pattern(n, rank, pat, device))
            g_mix.replay()
            torch.musa.synchronize()
            dist.barrier()
            outs_mix[pat] = [b.clone() for b in mix_bufs]
        for idx, n in enumerate(mix_elems):
            all_ok &= verify_dual(f"graph_mix[{idx}]_{n*2}B", rank, nranks, outs_mix[0][idx], outs_mix[1][idx])

        # 3. Verify 98-step (even) and 99-step (odd) graphs + 1-step inplace graph twice
        for steps in (98, 99):
            n_elems = 2560  # 5120 B
            d_in = torch.empty(n_elems, dtype=torch.bfloat16, device=device)
            d_out = torch.empty(n_elems, dtype=torch.bfloat16, device=device)
            d_in.copy_(make_pattern(n_elems, rank, 0, device))
            lsa_call(d_in, d_out)
            torch.musa.synchronize()
            dist.barrier()

            g = torch.musa.MUSAGraph()
            with torch.musa.graph(g, stream=work_stream):
                for _ in range(steps):
                    lsa_call(d_in, d_out)
            torch.musa.synchronize()
            dist.barrier()

            d_in.copy_(make_pattern(n_elems, rank, 0, device))
            d_out.zero_()
            g.replay()
            out_a = d_out.clone()
            torch.musa.synchronize()
            dist.barrier()

            d_in.copy_(make_pattern(n_elems, rank, 1, device))
            d_out.zero_()
            g.replay()
            out_b = d_out.clone()
            torch.musa.synchronize()
            dist.barrier()
            all_ok &= verify_dual(f"graph_{steps}step_5120B", rank, nranks, out_a, out_b)

        # 1-step in-place graph replayed twice
        d_ip = torch.empty(10240, dtype=torch.bfloat16, device=device)
        d_ip.copy_(make_pattern(10240, rank, 0, device))
        lsa_call(d_ip, d_ip)
        torch.musa.synchronize()
        dist.barrier()
        g_ip = torch.musa.MUSAGraph()
        with torch.musa.graph(g_ip, stream=work_stream):
            lsa_call(d_ip, d_ip)
        d_ip.copy_(make_pattern(10240, rank, 0, device))
        g_ip.replay()
        out_a = d_ip.clone()
        torch.musa.synchronize()
        dist.barrier()
        d_ip.copy_(make_pattern(10240, rank, 1, device))
        g_ip.replay()
        out_b = d_ip.clone()
        torch.musa.synchronize()
        dist.barrier()
        all_ok &= verify_dual("graph_1step_inplace_20KB", rank, nranks, out_a, out_b)

        # 4. Benchmarks: Python dist.all_reduce vs libqfnmx_lsa_ar (Eager & 98-step graph)
        bench_bytes = [5120, 20480, 40960]
        summary_rows = []
        for n_bytes in bench_bytes:
            n_elems = n_bytes // 2
            buf = torch.ones(n_elems, dtype=torch.bfloat16, device=device)

            def bench_eager_fn(fn):
                pilot = 20
                for _ in range(5):
                    fn()
                torch.musa.synchronize()
                dist.barrier()
                e0.record(work_stream)
                for _ in range(pilot):
                    fn()
                e1.record(work_stream)
                torch.musa.synchronize()
                p_ms = e0.elapsed_time(e1) / pilot
                n_run = sync_iters(rank, device, p_ms, 500, 20)
                dist.barrier()
                e0.record(work_stream)
                for _ in range(n_run):
                    fn()
                e1.record(work_stream)
                torch.musa.synchronize()
                dist.barrier()
                return (e0.elapsed_time(e1) * 1000.0) / n_run

            def bench_graph98_fn(fn):
                for _ in range(2):
                    fn()
                torch.musa.synchronize()
                dist.barrier()
                g = torch.musa.MUSAGraph()
                with torch.musa.graph(g, stream=work_stream):
                    for _ in range(98):
                        fn()
                torch.musa.synchronize()
                dist.barrier()
                pilot_rep = 5
                for _ in range(2):
                    g.replay()
                torch.musa.synchronize()
                dist.barrier()
                e0.record(work_stream)
                for _ in range(pilot_rep):
                    g.replay()
                e1.record(work_stream)
                torch.musa.synchronize()
                p_ms = e0.elapsed_time(e1) / pilot_rep
                n_rep = sync_iters(rank, device, p_ms, 50, 5)
                dist.barrier()
                e0.record(work_stream)
                for _ in range(n_rep):
                    g.replay()
                e1.record(work_stream)
                torch.musa.synchronize()
                dist.barrier()
                return (e0.elapsed_time(e1) * 1000.0) / (n_rep * 98)

            mccl_eag = bench_eager_fn(lambda: dist.all_reduce(buf))
            lsa_eag = bench_eager_fn(lambda: lsa_call(buf, buf))
            mccl_g98 = bench_graph98_fn(lambda: dist.all_reduce(buf))
            lsa_g98 = bench_graph98_fn(lambda: lsa_call(buf, buf))

            stats = torch.tensor([mccl_eag, lsa_eag, mccl_g98, lsa_g98], dtype=torch.float64, device=device)
            dist.all_reduce(stats, op=dist.ReduceOp.MAX)
            if rank == 0:
                summary_rows.append((n_bytes, *[float(x) for x in stats.cpu().tolist()]))

    if rank == 0:
        print(f"\n=== PYTHON MP PUSH-LSA BENCH (max across {nranks} procs, us/AR) ===", flush=True)
        print(f"{'bytes':>7s} | {'mccl_eag':>9s} {'lsa_eag':>9s} | {'mccl_g98':>9s} {'lsa_g98':>9s} | {'speedup':>7s}", flush=True)
        for nb, me, le, mg, lg in summary_rows:
            print(f"{nb:7d} | {me:9.2f} {le:9.2f} | {mg:9.2f} {lg:9.2f} | {mg/lg:6.2f}x", flush=True)

    ok_t = torch.tensor([1 if all_ok else 0], dtype=torch.int32, device=device)
    dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
    lib.qfnmx_lsa_destroy()
    dist.destroy_process_group()
    return 0 if int(ok_t.item()) == 1 else 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nranks", type=int, default=2)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--port", type=int, default=29688)
    ap.add_argument("--so", default="/h/musa52_so/libqfnmx_lsa_ar.so")
    args = ap.parse_args()

    if args.worker:
        sys.exit(run_worker(args.rank, args.nranks, args.so))

    env = os.environ.copy()
    env["MASTER_ADDR"] = "127.0.0.1"
    env["MASTER_PORT"] = str(args.port)
    procs = []
    for r in range(args.nranks):
        cmd = [
            sys.executable, __file__, "--worker",
            "--nranks", str(args.nranks),
            "--rank", str(r),
            "--so", args.so,
        ]
        procs.append(subprocess.Popen(cmd, env=env))
    rcs = [p.wait() for p in procs]
    print(f"Workers exited: {rcs}", flush=True)
    sys.exit(0 if all(rc == 0 for rc in rcs) else 1)


if __name__ == "__main__":
    main()
