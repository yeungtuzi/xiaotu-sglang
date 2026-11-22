#!/usr/bin/env python3
"""MTLink 端口是否彼此独立：同一时刻做 **两对** 不同的跨卡拷贝，看带宽能否相加。

判据：
  * 若两对各自 34.5 GB/s、合计 ~69 GB/s ⇒ 端口独立（per-pair 34.5 是单端口上限）；
  * 若合计仍 ~34.5 GB/s ⇒ 存在共享瓶颈（fabric/驱动单队列）。

用法：MUSA_VISIBLE_DEVICES=0,1,2 python musa_mtlink_ports.py
"""
import torch

N = 40 * 1024 * 1024  # 40 MB


def timed(fn, iters=5):
    torch.musa.synchronize()
    ev0, ev1 = torch.musa.Event(True), torch.musa.Event(True)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.musa.synchronize()
    return ev0.elapsed_time(ev1) / iters  # ms


def main():
    n = torch.musa.device_count()
    print(f"visible devices = {n}")
    if n < 3:
        print("需要 3 张卡（0,1,2）")
        return
    d0, d1, d2 = 0, 1, 2
    a = torch.empty(N, dtype=torch.uint8, device=f"musa:{d1}")
    b = torch.empty(N, dtype=torch.uint8, device=f"musa:{d2}")
    dst = torch.empty(N, dtype=torch.uint8, device=f"musa:{d0}")
    dst2 = torch.empty(N, dtype=torch.uint8, device=f"musa:{d0}")

    # 单对
    ms = timed(lambda: dst.copy_(a))
    print(f"单对 1->0      : {ms:.3f} ms  {N/ms/1e6:.1f} GB/s")
    ms = timed(lambda: dst.copy_(b))
    print(f"单对 2->0      : {ms:.3f} ms  {N/ms/1e6:.1f} GB/s")

    # 两对并发（不同 stream）
    s1 = torch.musa.Stream()
    s2 = torch.musa.Stream()
    def both():
        with torch.musa.stream(s1):
            dst.copy_(a)
        with torch.musa.stream(s2):
            dst2.copy_(b)
    ms = timed(both)
    print(f"两对并发 1->0 且 2->0 : {ms:.3f} ms  {2*N/ms/1e6:.1f} GB/s 聚合")

    # 同对双向（读 + 写）
    src0 = torch.empty(N, dtype=torch.uint8, device=f"musa:{d0}")
    def bidir():
        with torch.musa.stream(s1):
            dst.copy_(a)      # 读对端
        with torch.musa.stream(s2):
            src0.copy_(a)     # 再读一次（占位，避免写语义不确定）
    ms = timed(bidir)
    print(f"同对 2 并发读  : {ms:.3f} ms  {2*N/ms/1e6:.1f} GB/s 聚合")


if __name__ == "__main__":
    main()
