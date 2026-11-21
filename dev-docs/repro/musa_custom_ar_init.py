#!/usr/bin/env python3
"""复现 sglang 在 MUSA 上 "Setup Custom allreduce failed with ."（异常消息为空）并打印完整栈。

背景：启动日志里有
    Setup Custom allreduce failed with . To silence this warning, specify --disable-custom-all-reduce explicitly.
异常消息是空的 ⇒ 服务里所有 all-reduce 都退回 MCCL（decode 的 5 KB AR 也要 0.2-0.8 ms）。
若修好，decode 的 AR 就能走 sglang 自己的 MusaJitCustomAllreduce（预计 ~30-50 µs）。

用法：MUSA_VISIBLE_DEVICES=1,2 torchrun --nproc_per_node=2 musa_custom_ar_init.py
"""
import os
import traceback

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

    try:
        ca = MusaJitCustomAllreduce(
            group=dist.group.WORLD,
            device=torch.device(f"musa:{local_rank}"),
        )
        if rank == 0:
            print(f"OK: disabled={ca.disabled} world={ca.world_size} "
                  f"max_size={ca.max_size}", flush=True)
    except Exception as e:
        if rank == 0:
            print(f"FAIL: {type(e).__name__}: {e!r}", flush=True)
            traceback.print_exc()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
