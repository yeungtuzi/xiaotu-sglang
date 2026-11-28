"""J377：量 MoE 那组小 GEMM 的真实算力效率，判断 3.64 s 的 MoE 是"算子坏了"还是"形状就是这样"。

事实：MoE 每层 384 个专家，平均 128 token/专家，fp8 权重 [E, 2I, H/2] / [E, H, I/2]。
按 config（H=5120, I=2304）算：每层约 3.5 TFLOP，20 层 70 TFLOP；实测 MoE 3.44 s
⇒ **有效约 20 TFLOPS**（厂商 fp8 峰值 703，即 2.8%）。

本探针把这条 GEMM 拆开测：
  * batch=64（=BMM_CHUNK）时 bmm([64,128,5120] @ [64,5120,4608]) 的 fp8 / bf16 算力；
  * 同样的 FLOP 换成大 M（M=1024）看是不是 M 太小导致；
  * 与单次大 GEMM 对比。
"""
import time

import torch

dev = "musa:0"
H, I2, I = 5120, 4608, 2304


def bench(fn, name, flop, iters=5):
    for _ in range(2):
        fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.musa.synchronize()
    dt = (time.perf_counter() - t0) / iters
    tf = flop / dt / 1e12
    print(f"{name:52s} {dt*1e3:8.2f} ms  {tf:7.1f} TFLOPS", flush=True)


def main():
    for M in (128, 256, 512, 1024):
        for dt, dn in ((torch.float8_e4m3fn, "fp8"), (torch.bfloat16, "bf16")):
            batch = 64
            a = torch.randn(batch, M, H, device=dev).to(dt)
            b = torch.randn(batch, H, I2, device=dev).to(dt)
            flop = 2 * batch * M * H * I2
            try:
                bench(lambda: torch.bmm(a, b), f"bmm batch=64 M={M:4d} {dn}", flop)
            except Exception as e:
                print(f"bmm M={M} {dn}: {type(e).__name__}: {str(e)[:60]}", flush=True)

    # 对照组：单次大 GEMM（M=8192）
    a = torch.randn(8192, H, device=dev, dtype=torch.bfloat16)
    b = torch.randn(H, I2, device=dev, dtype=torch.bfloat16)
    bench(lambda: torch.mm(a, b), "mm M=8192 K=5120 N=4608 bf16", 2 * 8192 * H * I2)
    a8 = a.to(torch.float8_e4m3fn)
    b8 = b.to(torch.float8_e4m3fn)
    try:
        bench(lambda: torch.mm(a8, b8), "mm M=8192 K=5120 N=4608 fp8", 2 * 8192 * H * I2)
    except Exception as e:
        print(f"mm fp8: {type(e).__name__}: {str(e)[:60]}", flush=True)


if __name__ == "__main__":
    main()
