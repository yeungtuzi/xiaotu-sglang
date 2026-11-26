import torch, time, statistics

dev=torch.device('musa')
# One chunk (32 experts) of true ds41f scale tensors: w13=(32,4608,160), w2=(32,5120,72)
n=(32*4608*160)+(32*5120*72)
print('scale chunk bytes', n, n/2**20, 'MiB', flush=True)
page=torch.empty(n,dtype=torch.uint8)
page.fill_(127)
pin=torch.empty(n,dtype=torch.uint8,pin_memory=True)
pin.copy_(page)
gpu=torch.empty(n,dtype=torch.uint8,device=dev)
# warm path
for _ in range(3):
    gpu.copy_(page,non_blocking=True); torch.musa.synchronize()
    gpu.copy_(pin,non_blocking=True); torch.musa.synchronize()

def bench(src, reps=10):
    host=[]; evs=[]
    for _ in range(reps):
        e0=torch.musa.Event(enable_timing=True);e1=torch.musa.Event(enable_timing=True)
        t=time.perf_counter(); e0.record(); gpu.copy_(src,non_blocking=True);e1.record(); host.append(time.perf_counter()-t)
        torch.musa.synchronize();evs.append(e0.elapsed_time(e1))
    return statistics.median(host)*1000,statistics.median(evs)
print('pageable host_ms, device_ms',bench(page),flush=True)
print('pinned host_ms, device_ms',bench(pin),flush=True)
