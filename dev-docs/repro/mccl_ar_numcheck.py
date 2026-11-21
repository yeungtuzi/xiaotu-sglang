#!/usr/bin/env python3
"""MCCL all-reduce **数值**校验（每个协议一次启动，用 MCCL_PROTOS 选）。

构造两种"解析可验证"的输入：
  A) rank0 = x, rank1 = -x  ⇒ all_reduce 结果必须**逐位为 0**
  B) rank0 = x, rank1 =  x  ⇒ 结果必须等于 2x
覆盖从 1 KB 到 20 MB 的多种尺寸，报告 max|err|。

用法：MCCL_PROTOS=2 MUSA_VISIBLE_DEVICES=1,2 torchrun --nproc_per_node=2 mccl_ar_numcheck.py
"""
import os

import torch
import torch.distributed as dist


def main():
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.musa.set_device(local_rank)
    dist.init_process_group(backend="mccl")
    proto = os.environ.get("MCCL_PROTOS", "(default)")

    sizes = [
        ("512B", 256), ("4KB", 2048), ("64KB", 32768), ("512KB", 262144),
        ("2MB", 1048576), ("8MB", 4194304), ("20MB", 10485760),
    ]
    worst = 0.0
    bad = []
    for name, n in sizes:
        g = torch.Generator(device="cpu")
        g.manual_seed(1234 + n)
        base = torch.randn(n, generator=g, dtype=torch.float32)
        x = base.to(torch.bfloat16).to("musa")
        sign = 1.0 if rank == 0 else -1.0
        a = (x * sign)
        dist.barrier()
        dist.all_reduce(a)
        torch.musa.synchronize()
        err_zero = a.float().abs().max().item()

        a2 = x.clone()
        dist.barrier()
        dist.all_reduce(a2)
        torch.musa.synchronize()
        # bf16 加法：2x 在 2 的幂次上精确，参考用 fp32 计算后转 bf16
        ref2 = (x.float() * 2.0).to(torch.bfloat16).float()
        err_sum = (a2.float() - ref2).abs().max().item()
        worst = max(worst, err_zero, err_sum)
        tag = ""
        if err_zero > 0 or err_sum > 0:
            tag = "  <== 不一致"
            bad.append(name)
        if rank == 0:
            print(f"  {name:>5} : |sum=0| err={err_zero:.3e}   |sum=2x| err={err_sum:.3e}{tag}",
                  flush=True)
        dist.barrier()

    if rank == 0:
        print(f"MCCL_PROTOS={proto}  worst_err={worst:.3e}  "
              f"{'PASS' if not bad else 'FAIL@' + ','.join(bad)}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
