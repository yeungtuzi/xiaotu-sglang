"""J395：按 MoE 的真实搬运模式测 H2D —— **6 块 × 1.05 GiB，块间插入 event**。

背景：MoE 每层搬 6.33 GiB（`[xfer]` 实测），按 53 GiB/s 应 128 ms，但实测 190 ms/层。
两种解释：(a) 拷贝本身只有 33 GiB/s（分块+事件开销）；(b) 拷贝是线速，190-128=62 ms 是与 compute 没叠好。
这个探针直接量 (a)：纯拷贝、无计算。
"""
import time

import torch

GIB = 1 << 30


def main():
    dev = "musa:0"
    per = int(1.05 * GIB)
    host = torch.empty(per // 4, dtype=torch.float32, pin_memory=True)
    bufs = [torch.empty(per // 4, dtype=torch.float32, device=dev) for _ in range(2)]
    evs = [torch.musa.Event(enable_timing=True) for _ in range(8)]
    s = torch.musa.Stream()

    for _ in range(2):                      # 预热
        for i in range(6):
            bufs[i % 2].copy_(host, non_blocking=True)
    torch.musa.synchronize()

    for nchunk in (1, 3, 6):
        evs[0].record()
        t0 = time.perf_counter()
        with torch.musa.stream(s):
            for i in range(nchunk):
                bufs[i % 2].copy_(host, non_blocking=True)
                evs[(i + 1) % 8].record()
        torch.musa.current_stream().wait_event(evs[nchunk % 8])
        torch.musa.synchronize()
        dt = time.perf_counter() - t0
        gib = nchunk * per / GIB
        print(f"chunks={nchunk}  {gib:.2f} GiB  {dt * 1e3:8.1f} ms  {gib / dt:6.1f} GiB/s", flush=True)


if __name__ == "__main__":
    main()
