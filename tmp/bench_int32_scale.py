import torch,time,statistics
D=torch.device('musa');E,R,C=32,4608,160
src=torch.full((E,R,C),127,dtype=torch.int32)
u=src.view(torch.uint8).view(E,R,C,4)[...,0]
t=time.perf_counter();compact=u.contiguous(); c_ms=(time.perf_counter()-t)*1000
p=compact.pin_memory();torch.musa.synchronize()
gpu=torch.empty((E,R,C),dtype=torch.uint8,device=D)
print('source_MB',src.numel()*4/2**20,'compact_MB',compact.numel()/2**20,'compact_ms',round(c_ms,2),'pin',p.is_pinned(),flush=True)
def measure(mode,reps=20):
 hs=[]
 for _ in range(reps):
  t=time.perf_counter()
  if mode=='current':
   out=src.view(torch.uint8).view(E,R,C,4)[...,0].contiguous()
   d=out.to(D)
  else:
   d=p.to(D,non_blocking=True)
  torch.musa.synchronize();hs.append((time.perf_counter()-t)*1000)
 return statistics.median(hs)
print('current repeated host+sync ms',measure('current'),flush=True)
print('cached pinned repeated host+sync ms',measure('cached'),flush=True)
print('equal',torch.equal(gpu.to('cpu'),p))
