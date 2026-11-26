import torch,time,statistics
D=torch.device('musa'); n=32*4608*160
raw=torch.empty(n,dtype=torch.uint8); pin=raw.pin_memory(); dst=torch.empty(n,dtype=torch.uint8,device=D)
for method in ['to_block','to_nb','copy_nb']:
 vals=[]
 for _ in range(12):
  t=time.perf_counter()
  if method=='to_block': y=pin.to(D)
  elif method=='to_nb': y=pin.to(D,non_blocking=True)
  else: dst.copy_(pin,non_blocking=True);y=dst
  host=(time.perf_counter()-t)*1000
  torch.musa.synchronize();vals.append(host)
 print(method,'median host ms',statistics.median(vals), 'src pinned',pin.is_pinned(),flush=True)
