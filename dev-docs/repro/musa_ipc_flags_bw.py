#!/usr/bin/env python3
"""IPC 打开 flag 对跨卡带宽的影响：0x01=普通 peer、0x02/0x03=MTLink 单/双向交织、0x04~0x06 异构交织。

头文件依据（`/usr/local/musa-4.3.5/include/driver_types.h:116-120`）：
  musaIpcMemLazyUnidirInterleavePeerAccess      0x02  (mtlink/pcie ratio 9:55)
  musaIpcMemLazyBidirInterleavePeerAccess       0x03  (1:3)
  musaIpcMemLazyHeteroInterleavePeerAccess      0x04  (1:3)
  musaIpcMemLazyHeteroBidirInterleavePeerAccess 0x05  (2:3)
  musaIpcMemLazyHalfInterleavePeerAccess        0x06  (3:5)
⇒ 若这些 flag 才真正启用 MTLink 交织，带宽应显著高于 0x01。

用法：MUSA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --nproc_per_node=2 musa_ipc_flags_bw.py
"""
import ctypes
import os

import torch
import torch.distributed as dist

rt = ctypes.CDLL("/usr/local/musa-4.3.5/lib/libmusart.so")
N = 32 * 1024 * 1024  # 32 MB


class H(ctypes.Structure):
    _fields_ = [("b", ctypes.c_uint8 * 64)]


rt.musaIpcGetMemHandle.restype = ctypes.c_int
rt.musaIpcGetMemHandle.argtypes = [ctypes.POINTER(H), ctypes.c_void_p]
rt.musaIpcOpenMemHandle.restype = ctypes.c_int
rt.musaIpcOpenMemHandle.argtypes = [ctypes.POINTER(ctypes.c_void_p), H, ctypes.c_uint]


def main():
    rank = int(os.environ.get("RANK", "0"))
    lr = int(os.environ.get("LOCAL_RANK", "0"))
    torch.musa.set_device(lr)
    dist.init_process_group(backend="mccl")

    src = torch.ones(N, dtype=torch.uint8, device="musa")
    h = H()
    assert rt.musaIpcGetMemHandle(ctypes.byref(h), ctypes.c_void_p(src.data_ptr())) == 0
    hb = torch.frombuffer(bytearray(bytes(h.b)), dtype=torch.uint8).to("musa")
    peer = torch.zeros(64, dtype=torch.uint8, device="musa")
    if rank == 0:
        dist.send(hb, dst=1); dist.recv(peer, src=1)
    else:
        dist.recv(peer, src=0); dist.send(hb, dst=0)
    info = bytes(peer.cpu().tolist())

    # 只有 rank1 去打开 rank0 的内存并测"读对端"带宽
    for flag in (1, 2, 3, 4, 5, 6):
        p = ctypes.c_void_p()
        hh = H()
        for i, v in enumerate(info):
            hh.b[i] = v
        rc = rt.musaIpcOpenMemHandle(ctypes.byref(p), hh, flag)
        if rc != 0:
            if rank == 0:
                print(f"flag=0x{flag:02x}: open rc={rc}", flush=True)
            dist.barrier()
            continue
        mapped = int(p.value)
        # 用 ctypes 里的 musaMemcpyAsync 把对端数据拷到本地，测读带宽
        dst = torch.zeros(N, dtype=torch.uint8, device="musa")
        rt.musaMemcpyAsync.restype = ctypes.c_int
        rt.musaMemcpyAsync.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                                       ctypes.c_int, ctypes.c_void_p]
        stream = torch.musa.current_stream().musa_stream

        def run():
            rt.musaMemcpyAsync(ctypes.c_void_p(dst.data_ptr()), ctypes.c_void_p(mapped),
                               ctypes.c_size_t(N), 4, ctypes.c_void_p(stream))

        for _ in range(2):
            run()
        torch.musa.synchronize()
        e0, e1 = torch.musa.Event(True), torch.musa.Event(True)
        e0.record()
        for _ in range(5):
            run()
        e1.record()
        torch.musa.synchronize()
        ms = e0.elapsed_time(e1) / 5
        if rank == 0:
            print(f"flag=0x{flag:02x}: peer read {N/ms/1e6:6.1f} GB/s", flush=True)
        dist.barrier()
        rt.musaIpcCloseMemHandle(ctypes.c_void_p(mapped))
        dist.barrier()

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
