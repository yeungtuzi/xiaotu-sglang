#!/usr/bin/env python3
"""顺序读 vs 随机读的 HBM 带宽。"""
import ctypes

import torch

LIB = "/home/mccuseradmin/s5000/transfer/ar_cpp/libqfnmx_bw.so"
torch.musa.set_device(0)
lib = ctypes.CDLL(LIB)
lib.seq_run.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_uint64]
lib.rand_run.argtypes = [ctypes.c_uint64] * 4 + [ctypes.c_int] * 2 + [ctypes.c_uint64]
out = torch.zeros(4, dtype=torch.float32, device="musa")

GB = 512 << 20            # 512 MB
n4 = GB // 16
buf = torch.empty(GB // 4, dtype=torch.int32, device="musa")
idx = torch.randint(0, n4, (1 << 20,), dtype=torch.int32, device="musa")
st = lambda: torch.musa.current_stream().musa_stream


def timeit(fn, nbytes, reps=10):
    for _ in range(2):
        fn()
    torch.musa.synchronize()
    e0, e1 = torch.musa.Event(True), torch.musa.Event(True)
    e0.record()
    for _ in range(reps):
        fn()
    e1.record()
    torch.musa.synchronize()
    ms = e0.elapsed_time(e1) / reps
    return ms, nbytes / (ms * 1e-3) / 1e9


for blocks, threads in ((1024, 256), (4096, 256)):
    ms, gbs = timeit(lambda: lib.seq_run(st(), buf.data_ptr(), n4, blocks, threads, out.data_ptr()), GB)
    print(f"顺序读 blocks={blocks:5d}: {ms:7.2f} ms => {gbs:6.1f} GB/s")

nr = idx.numel()
nbytes = nr * 16
for blocks, threads in ((1024, 256), (4096, 256)):
    ms, gbs = timeit(lambda: lib.rand_run(st(), buf.data_ptr(), idx.data_ptr(), nr, blocks, threads, out.data_ptr()), nbytes)
    print(f"随机读 blocks={blocks:5d}: {ms:7.2f} ms => {gbs:6.1f} GB/s (1M 次 16B 随机访问)")
