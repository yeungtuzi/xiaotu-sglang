#!/usr/bin/env python3
"""用自研 MUSA C++ kernel 做 TP=2 all-reduce：正确性对拍 MCCL + 延迟测量。

用法：MUSA_VISIBLE_DEVICES=1,2 PYTHONPATH=... python -m torch.distributed.run \
        --nproc_per_node=2 test_ar_cpp.py
"""
import ctypes
import os
import time

import torch
import torch.distributed as dist

LIB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libqfnmx_ar.so")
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
    ar.qfnmx_ar_launch.restype = ctypes.c_int
    ar.qfnmx_ar_launch.argtypes = [ctypes.c_uint64] + [ctypes.c_uint64] * 6 + [ctypes.c_int] * 4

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

    sizes = [(2560, 256)]
    for N, BLOCK in sizes:
        NBLK = (N + BLOCK - 1) // BLOCK
        g = torch.Generator(device="cpu")
        g.manual_seed(1234 + N)
        base = torch.randn(N, generator=g).to(torch.bfloat16).to("musa")
        mine = (base.float() * (rank + 1)).contiguous()
        ref = mine.clone()
        dist.all_reduce(ref)
        my_stage = torch.zeros(N, dtype=torch.float32, device="musa")
        my_flag = torch.zeros(NBLK, dtype=torch.int32, device="musa")
        out = torch.zeros(N, dtype=torch.float32, device="musa")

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

        def run(seq):
            rc = ar.qfnmx_ar_launch(
                stream, mine.data_ptr(), my_stage.data_ptr(), peer_stage,
                my_flag.data_ptr(), peer_flag, out.data_ptr(),
                N, BLOCK, seq, 2_000_000)
            assert rc == 0, f"launch rc={rc}"

        # 冒烟：只做 1 次，若挂住说明 flag 永远等不到（外层有 timeout 兜底）
        run(1)
        torch.musa.synchronize()
        print(f"[smoke] rank{rank} out[0]={float(out[0].item()):.3f} "
              f"expect={float(ref[0].item()):.3f} myflag={int(my_flag[0].item())}",
              flush=True)
        my_stage.zero_()
        bad = 0
        for t in range(2, 51):
            dist.barrier()
            run(t)
            torch.musa.synchronize()
            if not bool((out == ref).all().item()):
                bad += 1
            my_stage.zero_()

        ts = []
        for t in range(100, 400):
            dist.barrier()
            t0 = time.perf_counter()
            run(t)
            torch.musa.synchronize()
            ts.append((time.perf_counter() - t0) * 1e6)
        ts.sort()
        if rank == 0:
            print(f"N={N:6d} block={BLOCK} mismatch={bad}/50  latency min {ts[0]:.1f} "
                  f"p50 {ts[len(ts)//2]:.1f} max {ts[-1]:.1f} µs", flush=True)
        dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
