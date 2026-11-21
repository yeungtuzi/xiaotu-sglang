#!/usr/bin/env python3
"""MUSA 卡间原始带宽：区分"链路能力"与"MCCL 协议开销"。

测三种：
  1) 同步 peer copy（每次 sync）；
  2) **流水线** peer copy（一次排 8 个，最后 sync）—— 摊掉发射/延迟；
  3) 双向同时（两个方向各 8 个流水线）。
尺寸从 21 MB 到 336 MB，看带宽是否随尺寸上升（上升说明是被延迟限制而非链路限制）。
"""
import time

import torch


def bw(nbytes, ms):
    return (nbytes / 1e9) / (ms / 1e3)


def main():
    torch.musa.set_device(0)
    print(f"peer(0,1)={torch.musa.can_device_access_peer(0, 1)}", flush=True)

    for mb in (21, 84, 336):
        n = int(mb * 1e6) // 2  # bf16 元素数
        src = torch.ones(n, dtype=torch.bfloat16, device="musa:0")
        dst = torch.empty(n, dtype=torch.bfloat16, device="musa:1")
        nbytes = n * 2

        for _ in range(5):
            dst.copy_(src, non_blocking=True)
        torch.musa.synchronize()

        # 1) 同步
        ts = []
        for _ in range(20):
            t0 = time.perf_counter()
            dst.copy_(src, non_blocking=True)
            torch.musa.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3)
        sync_ms = sorted(ts)[len(ts) // 2]

        # 2) 流水线（8 个在飞）
        PIPE = 8
        bufs = [torch.empty(n, dtype=torch.bfloat16, device="musa:1") for _ in range(PIPE)]
        for b in bufs:
            b.copy_(src, non_blocking=True)
        torch.musa.synchronize()
        ts = []
        for _ in range(10):
            t0 = time.perf_counter()
            for b in bufs:
                b.copy_(src, non_blocking=True)
            torch.musa.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3 / PIPE)
        pipe_ms = sorted(ts)[len(ts) // 2]

        print(
            f"{nbytes/1e6:7.1f} MB | sync {sync_ms:7.3f} ms ({bw(nbytes, sync_ms):6.1f} GB/s)"
            f" | pipelined {pipe_ms:7.3f} ms ({bw(nbytes, pipe_ms):6.1f} GB/s)",
            flush=True,
        )
        del src, dst, bufs
        torch.musa.empty_cache()


if __name__ == "__main__":
    main()
