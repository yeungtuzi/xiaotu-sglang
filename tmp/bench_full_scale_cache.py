import torch,time,statistics
E,R,C=384,4608,160
src=torch.empty((E,R,C),dtype=torch.int32)
# one byte per packed scale group is the low byte of each int32
u=src.view(torch.uint8).view(E,R,C,4)[...,0]
out=torch.empty((E,R,C),dtype=torch.uint8,pin_memory=True)
t=time.perf_counter();out.copy_(u);tcopy=time.perf_counter()-t
print('layer compact+pin copy s',round(tcopy,3),'bytes GiB',round(out.numel()/2**30,3),'pinned',out.is_pinned(),flush=True)
# warm transfer a 32-expert chunk
chunk=out[:32].reshape(-1)
dst=torch.empty_like(chunk,device='musa')
vals=[]
for _ in range(10):
 t=time.perf_counter();dst.copy_(chunk,non_blocking=True);torch.musa.synchronize();vals.append((time.perf_counter()-t)*1000)
print('chunk pinned transfer+sync median ms',round(statistics.median(vals),3),'size MiB',round(chunk.numel()/2**20,2),flush=True)
