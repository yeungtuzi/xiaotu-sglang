import torch,time,statistics
D=torch.device('musa')
shape=(32,4608,160)
n=shape[0]*shape[1]*shape[2]
page=torch.empty(n,dtype=torch.uint8); page.fill_(127)
pin=torch.empty(n,dtype=torch.uint8,pin_memory=True)
gpu=torch.empty(n,dtype=torch.uint8,device=D)
for _ in range(3): gpu.copy_(page,non_blocking=True);torch.musa.synchronize()

def run(mode,reps=20):
    host=[]; dev=[]
    for _ in range(reps):
        e0=torch.musa.Event(enable_timing=True);e1=torch.musa.Event(enable_timing=True)
        t=time.perf_counter()
        if mode=='page':
            e0.record();gpu.copy_(page,non_blocking=True);e1.record()
        elif mode=='scratch':
            pin.copy_(page)
            e0.record();gpu.copy_(pin,non_blocking=True);e1.record()
        else:
            e0.record();gpu.copy_(pin,non_blocking=True);e1.record()
        torch.musa.synchronize()
        host.append((time.perf_counter()-t)*1000);dev.append(e0.elapsed_time(e1))
    return statistics.median(host),statistics.median(dev)
print('page pageable host+sync / event ms',run('page'),flush=True)
print('scratch pageable->pinned->DMA host+sync / event ms',run('scratch'),flush=True)
print('already-pinned host+sync / event ms',run('pinned'),flush=True)
