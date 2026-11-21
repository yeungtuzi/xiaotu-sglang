#!/usr/bin/env python3
"""MUSA JIT custom all-reduce 数值校验：与 MCCL 的结果逐元素比对。

背景：打开 `SGLANG_MUSA_USE_JIT_ALL_REDUCE=1` 后 prefill +8.3%、decode +27.5%，
但**语义闸门失败**（总结退化）⇒ 怀疑该 kernel 归约不正确。
本脚本在隔离环境里直接比：同一份输入，custom AR 的结果 vs MCCL all_reduce 的结果。

用法：MUSA_VISIBLE_DEVICES=1,2 SGLANG_MUSA_USE_JIT_ALL_REDUCE=1 \
      torchrun --nproc_per_node=2 musa_custom_ar_numcheck.py
"""
import os

import torch
import torch.distributed as dist


def main():
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.musa.set_device(local_rank)
    dist.init_process_group(backend="mccl")

    from sglang.srt.distributed.device_communicators.custom_all_reduce import (
        MusaJitCustomAllreduce,
    )

    ca = MusaJitCustomAllreduce(group=dist.group.WORLD, device=torch.device(f"musa:{local_rank}"))
    if rank == 0:
        print(f"custom AR disabled={ca.disabled} world={ca.world_size}", flush=True)

    for name, n in (("2560 (decode)", 2560), ("2.6M (prefill)", 1310720), ("10M", 5242880)):
        g = torch.Generator(device="cpu")
        g.manual_seed(4321 + n)
        base = torch.randn(n, generator=g, dtype=torch.float32).to(torch.bfloat16).to("musa")
        mine = (base * (rank + 1)).contiguous()          # rank0 = x, rank1 = 2x

        ref = mine.clone()
        dist.all_reduce(ref)                              # MCCL 作为基准
        got = mine.clone()
        ok_used = bool(ca.should_custom_ar(got))
        ca.custom_all_reduce(got)
        torch.musa.synchronize()

        err = (got.float() - ref.float()).abs().max().item()
        rel = err / max(ref.float().abs().max().item(), 1e-6)
        if rank == 0:
            print(
                f"  {name:>14}: used={ok_used} max_err={err:.3e} rel={rel:.3e} "
                f"{'OK' if err == 0 else 'MISMATCH'}",
                flush=True,
            )
        dist.barrier()

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
