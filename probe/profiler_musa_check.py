"""检查 torch.profiler 在 MUSA 上是否可用（要设备侧 kernel 级分解就必须靠它）。"""
import torch

dev = "musa:0"
a = torch.randn(2048, 4096, device=dev, dtype=torch.bfloat16)
b = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)


def work():
    for _ in range(10):
        torch.mm(a.view(2048, 4096), b).sum()


work()
torch.musa.synchronize()

from torch.profiler import ProfilerActivity, profile

acts = [ProfilerActivity.CPU]
for name in ("CUDA", "MUSA", "XPU"):
    if hasattr(ProfilerActivity, name):
        acts.append(getattr(ProfilerActivity, name))
        print("found activity:", name, flush=True)
try:
    with profile(activities=acts) as prof:
        work()
        torch.musa.synchronize()
    print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=12), flush=True)
except Exception as e:
    print("profiler failed:", type(e).__name__, e, flush=True)
