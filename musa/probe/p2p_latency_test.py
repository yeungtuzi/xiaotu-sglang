"""MUSA TP=2 卡间链路：P2P 能力 + 小消息 allreduce 延迟 + P2P 带宽。"""
import os

import torch
import torchada  # noqa: F401
import torch.distributed as dist
import torch.multiprocessing as mp


def worker(rank: int, world: int):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29585"
    torch.musa.set_device(torch.device(f"musa:{rank}"))
    dev = torch.device(f"musa:{rank}")
    dist.init_process_group("mccl", rank=rank, world_size=world)

    # P2P 能力
    peer = None
    try:
        peer = torch.musa.can_device_access_peer(0, 1)
    except Exception as e:
        peer = f"n/a({type(e).__name__})"
    if rank == 0:
        print(f"[topo] can_device_access_peer(0,1) = {peer}", flush=True)

    # 小消息 allreduce 延迟（模拟 per-layer TP allreduce：hidden 2560 bf16 ≈ 5 KB）
    for nbytes in (5120, 20480, 1 << 20, 64 << 20):
        n = nbytes // 2
        x = torch.ones(n, device=dev, dtype=torch.bfloat16)
        for _ in range(10):
            dist.all_reduce(x)
        torch.musa.synchronize()
        iters = 50 if nbytes <= (1 << 20) else 10
        t0 = torch.musa.Event(enable_timing=True)
        t1 = torch.musa.Event(enable_timing=True)
        t0.record()
        for _ in range(iters):
            dist.all_reduce(x)
        t1.record()
        torch.musa.synchronize()
        ms = t0.elapsed_time(t1) / iters
        bw = (nbytes / 1e6) / (ms / 1e3) if ms else 0
        if rank == 0:
            print(
                f"[allreduce] {nbytes/1024:8.1f} KB  {ms*1000:9.1f} us/iter  ~{bw:7.1f} MB/s",
                flush=True,
            )

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    mp.spawn(worker, args=(2,), nprocs=2, join=True)
    print("P2P_TEST_DONE", flush=True)
