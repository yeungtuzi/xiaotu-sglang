"""J370：标定 pinned→MUSA 的 H2D 带宽，看 MoE 的 6.8 GB/层到底是不是真到了线速。

现状数字：MoE 每层 6 个 chunk × 1.13 GB，实测约 124 ms/层 ⇒ 有效 **55 GB/s**。
但 MoE 调用内部实测 181 ms/层（含未重叠的 compute 57 ms），说明 DMA 与 compute 只部分重叠。

本探针回答三个问题：
1. 单次大拷贝（6.8 GB）与 6 次 1.13 GB 拷贝的带宽差多少？→ 决定要不要改成整层一次搬运。
2. 用**两条 copy stream** 并行拷贝能不能超过单条？→ 决定多流预取有没有意义（PCIe 是共享的，
   通常不能，但 MUSA 的 DMA 引擎数未知）。
3. 实测峰值带宽是多少 GB/s？→ 给出"每层 6.8 GB 的理论下限"。
"""
import time

import torch

dev = "musa:0"
GB = 1024 ** 3


def bench(fn, name, nbytes, iters=3):
    for _ in range(1):
        fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.musa.synchronize()
    dt = (time.perf_counter() - t0) / iters
    bw = nbytes / dt / 2 ** 30
    print(f"{name:38s} {dt*1e3:8.1f} ms  {bw:6.1f} GiB/s", flush=True)
    return dt


def main():
    total = 6.8 * GB
    n6 = int(total / 6)
    host = torch.empty(int(total), dtype=torch.uint8, pin_memory=True)
    host.fill_(1)
    devbuf = torch.empty(int(total), dtype=torch.uint8, device=dev)
    print(f"pinned={total/GB:.1f} GiB  device={torch.musa.mem_get_info(dev)[0]/GB:.1f} GiB free",
          flush=True)

    bench(lambda: devbuf.copy_(host, non_blocking=True), "整层 1×6.8GiB（单次）", total)

    def six():
        for i in range(6):
            devbuf[i * n6:(i + 1) * n6].copy_(host[i * n6:(i + 1) * n6], non_blocking=True)

    bench(six, "6×1.13GiB 顺序（同一条流）", total)

    st2 = torch.musa.Stream() if hasattr(torch.musa, "Stream") else None
    if st2 is not None:
        def two_streams():
            half = int(total // 2)
            with torch.musa.stream(st2):
                devbuf[half:].copy_(host[half:], non_blocking=True)
            devbuf[:half].copy_(host[:half], non_blocking=True)

        bench(two_streams, "两条流各半（3.4GiB×2）", total)
    else:
        print("torch.musa.Stream 不可用，跳过双流测试", flush=True)


if __name__ == "__main__":
    main()
