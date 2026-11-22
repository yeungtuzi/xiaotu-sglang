#!/usr/bin/env python3
"""测第 2 版自制 AR（拷贝引擎写 flag + 内核自旋）。三种 flag 读法分别验证。"""
import ctypes
import os
import time

import torch
import torch.distributed as dist

LIB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libqfnmx_ar2.so")
rt = ctypes.CDLL("/usr/local/musa-4.3.5/lib/libmusart.so")


class H(ctypes.Structure):
    _fields_ = [("b", ctypes.c_uint8 * 64)]


def main():
    rank = int(os.environ.get("RANK", "0"))
    lr = int(os.environ.get("LOCAL_RANK", "0"))
    torch.musa.set_device(lr)
    rt.musaDeviceEnablePeerAccess.restype = ctypes.c_int
    rt.musaDeviceEnablePeerAccess.argtypes = [ctypes.c_int, ctypes.c_uint]
    rt.musaDeviceEnablePeerAccess(1 - lr, 0)
    dist.init_process_group(backend="mccl")

    ar = ctypes.CDLL(LIB)
    ar.qfnmx_ar2_run.restype = ctypes.c_int
    ar.qfnmx_ar2_run.argtypes = ([ctypes.c_uint64] * 8) + [ctypes.c_int] * 5 + [ctypes.c_uint64] + [ctypes.c_int] * 2

    rt.musaIpcGetMemHandle.restype = ctypes.c_int
    rt.musaIpcGetMemHandle.argtypes = [ctypes.POINTER(H), ctypes.c_void_p]
    rt.musaIpcOpenMemHandle.restype = ctypes.c_int
    rt.musaIpcOpenMemHandle.argtypes = [ctypes.POINTER(ctypes.c_void_p), H, ctypes.c_uint]

    def gh(t):
        h = H()
        assert rt.musaIpcGetMemHandle(ctypes.byref(h), ctypes.c_void_p(t.data_ptr())) == 0
        return bytes(h.b)

    def oh(hb):
        h = H()
        for i, v in enumerate(hb):
            h.b[i] = v
        p = ctypes.c_void_p()
        rc = rt.musaIpcOpenMemHandle(ctypes.byref(p), h, 1)
        assert rc == 0, f"open rc={rc}"
        return int(p.value)

    N, BLOCK = 2560, 256
    NBLK = (N + BLOCK - 1) // BLOCK
    g = torch.Generator(device="cpu")
    g.manual_seed(7)
    base = torch.randn(N, generator=g).to(torch.bfloat16).to("musa")
    mine = (base.float() * (rank + 1)).contiguous()
    ref = mine.clone()
    dist.all_reduce(ref)

    my_stage = torch.zeros(N, dtype=torch.float32, device="musa")
    my_flag = torch.zeros(1, dtype=torch.int32, device="musa")
    out = torch.zeros(N, dtype=torch.float32, device="musa")
    iters = torch.zeros(1, dtype=torch.int32, device="musa")
    seqs = torch.arange(1, 4097, dtype=torch.int32, device="musa")

    hs = torch.frombuffer(bytearray(gh(my_stage)), dtype=torch.uint8).to("musa")
    hf = torch.frombuffer(bytearray(gh(my_flag)), dtype=torch.uint8).to("musa")
    ps = torch.zeros(64, dtype=torch.uint8, device="musa")
    pf = torch.zeros(64, dtype=torch.uint8, device="musa")
    if rank == 0:
        dist.send(hs, dst=1); dist.send(hf, dst=1); dist.recv(ps, src=1); dist.recv(pf, src=1)
    else:
        dist.recv(ps, src=0); dist.recv(pf, src=0); dist.send(hs, dst=0); dist.send(hf, dst=0)
    peer_stage = oh(bytes(ps.cpu().tolist()))
    peer_flag = oh(bytes(pf.cpu().tolist()))
    stream = torch.musa.current_stream().musa_stream

    for mode, name in ((0, "volatile"), (1, "atomicAdd"), (2, "ld.cg")):
        # 先把两侧清理干净
        my_stage.zero_(); my_flag.zero_(); iters.zero_()
        torch.musa.synchronize(); dist.barrier()
        seq = 1
        ar.qfnmx_ar2_run(stream, mine.data_ptr(), my_stage.data_ptr(), peer_stage,
                         my_flag.data_ptr(), peer_flag, out.data_ptr(),
                         seqs.data_ptr() + (seq - 1) * 4, N, BLOCK, seq, 200000, mode,
                         iters.data_ptr(), lr, 1 - lr)
        torch.musa.synchronize()
        ok = bool((out == ref).all().item())
        if rank == 0:
            print(f"mode={name:10s} ok={ok} out0={float(out[0]):.3f} ref0={float(ref[0]):.3f} "
                  f"spin_iters={int(iters[0])} flag={int(my_flag[0])}", flush=True)
        dist.barrier()

    # 延迟（用 mode=2 或第一个 ok 的模式）
    ts = []
    for t in range(2, 202):
        dist.barrier()
        my_stage.zero_()
        t0 = time.perf_counter()
        ar.qfnmx_ar2_run(stream, mine.data_ptr(), my_stage.data_ptr(), peer_stage,
                         my_flag.data_ptr(), peer_flag, out.data_ptr(),
                         seqs.data_ptr() + (t - 1) * 4, N, BLOCK, t, 200000, 2, iters.data_ptr(), lr, 1 - lr)
        torch.musa.synchronize()
        ts.append((time.perf_counter() - t0) * 1e6)
    ts.sort()
    if rank == 0:
        print(f"latency(5KB, 含 host 开销) min {ts[0]:.1f} p50 {ts[len(ts)//2]:.1f} "
              f"p90 {ts[int(len(ts)*0.9)]:.1f} max {ts[-1]:.1f} µs", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
