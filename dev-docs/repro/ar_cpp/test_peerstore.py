#!/usr/bin/env python3
"""最小验证：C++ kernel 的普通 store 能否写进 IPC 映射的对端显存（无任何同步）。"""
import ctypes
import os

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
    rc_peer = rt.musaDeviceEnablePeerAccess(1 - lr, 0)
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
        print(f"[rank{rank}] open rc={rc} ptr=0x{(p.value or 0):x}", flush=True)
        return int(p.value or 0)

    N = 256
    my_stage = torch.zeros(N, dtype=torch.float32, device="musa")
    my_flag = torch.zeros(1, dtype=torch.int32, device="musa")
    mine = torch.full((N,), float(rank + 1), dtype=torch.float32, device="musa")
    out = torch.zeros(N, dtype=torch.float32, device="musa")
    iters = torch.zeros(1, dtype=torch.int32, device="musa")
    seqs = torch.arange(1, 65, dtype=torch.int32, device="musa")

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
    print(f"[rank{rank}] peer_enable_rc={rc_peer} my_stage=0x{my_stage.data_ptr():x} "
          f"peer_stage=0x{peer_stage:x}", flush=True)

    # 只做"写对端 stage"，flag 用 1 个不可能满足的值（spin 立即超时），看数据有没有到
    ar.qfnmx_ar2_run(stream, mine.data_ptr(), my_stage.data_ptr(), peer_stage,
                     my_flag.data_ptr(), peer_flag, out.data_ptr(), seqs.data_ptr(),
                     N, 256, 1, 1, 0, iters.data_ptr(), lr, 1 - lr)
    torch.musa.synchronize()
    dist.barrier()
    torch.musa.synchronize()
    print(f"[rank{rank}] my_stage[0]={float(my_stage[0].item()):.1f} "
          f"(期望 {2.0 if rank == 0 else 1.0})", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
