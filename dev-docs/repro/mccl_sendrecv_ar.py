#!/usr/bin/env python3
"""用 MCCL 的**点对点**(isend/irecv) 实现 TP=2 all-reduce，并测延迟/带宽。

动机（本轮实测）：
  * 官方 `mccl_test/sendrecv_perf` 在 64 MB 上跑到 **491 GB/s**（in-place 1118 GB/s）
    ⇒ MTLink 完全没问题；
  * 但 MCCL 的 **all_reduce**（PROTOS=2）在 21 MB 上只有 ~19 GB/s 有效带宽。
  也就是说"点对点快、集合通信慢"。于是改用 isend/irecv + 本地相加：

      peer_buf = recv(peer)
      send(x, peer)
      x += peer_buf

用法：MUSA_VISIBLE_DEVICES=1,2 python -m torch.distributed.run --nproc_per_node=2 \
        mccl_sendrecv_ar.py
"""
import os
import time

import torch
import torch.distributed as dist


def main():
    rank = int(os.environ.get("RANK", "0"))
    lr = int(os.environ.get("LOCAL_RANK", "0"))
    torch.musa.set_device(lr)
    dist.init_process_group(backend="mccl")
    peer = 1 - rank

    sizes = [2560, 2560 * 8, 2560 * 1024, 2560 * 4096]   # 5KB / 40KB / 5MB / 21MB (bf16)
    for n in sizes:
        x = torch.ones(n, dtype=torch.bfloat16, device="musa") * (rank + 1)
        buf = torch.empty_like(x)

        def ar_sendrecv():
            rs = dist.isend(x, peer)
            rr = dist.irecv(buf, peer)
            rs.wait()
            rr.wait()
            torch.add(x, buf, out=x)

        # 正确性
        ok = True
        for _ in range(3):
            x.fill_(rank + 1)
            ar_sendrecv()
            torch.musa.synchronize()
            ok = ok and bool((x == 3.0).all().item())

        # 延迟
        ts = []
        for _ in range(50):
            dist.barrier()
            x.fill_(rank + 1)
            t0 = time.perf_counter()
            ar_sendrecv()
            torch.musa.synchronize()
            ts.append((time.perf_counter() - t0) * 1e6)
        ts.sort()
        # MCCL all_reduce 对照
        ts2 = []
        for _ in range(50):
            dist.barrier()
            x.fill_(rank + 1)
            t0 = time.perf_counter()
            dist.all_reduce(x)
            torch.musa.synchronize()
            ts2.append((time.perf_counter() - t0) * 1e6)
        ts2.sort()
        if rank == 0:
            gb = n * 2 * 2 / (ts[len(ts) // 2] * 1e3)
            gb2 = n * 2 * 2 / (ts2[len(ts2) // 2] * 1e3)
            print(f"n={n:8d} ({n*2/1024:8.1f} KB)  sendrecv+add: p50 {ts[len(ts)//2]:8.1f} µs "
                  f"({gb:6.1f} GB/s) | all_reduce: p50 {ts2[len(ts2)//2]:8.1f} µs ({gb2:6.1f} GB/s) "
                  f"| ok={ok}", flush=True)
        dist.barrier()

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
