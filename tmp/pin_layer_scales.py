import torch,time
# ds41f layer scale bytes = (384*4608*160 + 384*5120*72) ~= 404 MiB
w13_n=384*4608*160
w2_n=384*5120*72
x1=torch.empty(w13_n,dtype=torch.uint8)
x2=torch.empty(w2_n,dtype=torch.uint8)
for name,x in [('w13',x1),('w2',x2)]:
 t=time.perf_counter();p=x.pin_memory();dt=time.perf_counter()-t
 print(name,'bytes',x.numel(),'seconds',round(dt,3),'GiB/s',round(x.numel()/dt/2**30,2),'pinned',p.is_pinned(),flush=True)
