"""MUSA: MCCL allreduce 在侧流上被图捕获 + replay 是否安全。"""
import os
import threading

import torch
import torchada  # noqa: F401
import torch.distributed as dist
import torch.multiprocessing as mp


def worker(rank: int, world: int):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29581"
    torch.musa.set_device(torch.device(f"musa:{rank}"))
    dist.init_process_group("mccl", rank=rank, world_size=world)
    dev = torch.device(f"musa:{rank}")

    main = torch.musa.current_stream()
    side = torch.musa.Stream()

    x = torch.ones(4096, device=dev, dtype=torch.float32) * (rank + 1)
    dist.all_reduce(x)
    torch.musa.synchronize()

    g = torch.musa.MUSAGraph()
    with torch.musa.graph(g):
        ev = torch.musa.Event()
        ev.record(main)
        side.wait_event(ev)
        with torch.musa.stream(side):
            dist.all_reduce(x)      # 侧流上的集合通信
        ev2 = torch.musa.Event()
        ev2.record(side)
        main.wait_event(ev2)

    x.fill_(float(rank + 1))
    torch.musa.synchronize()

    done = threading.Event()

    def replay():
        g.replay()
        torch.musa.synchronize()
        done.set()

    threading.Thread(target=replay, daemon=True).start()
    if not done.wait(20):
        print(f"[rank{rank}] SIDE_STREAM_STUCK", flush=True)
        os._exit(9)
    print(f"[rank{rank}] SIDE_STREAM_OK allreduce_x0={float(x[0].item())}", flush=True)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    mp.spawn(worker, args=(2,), nprocs=2, join=True)
    print("TEST_DONE", flush=True)
