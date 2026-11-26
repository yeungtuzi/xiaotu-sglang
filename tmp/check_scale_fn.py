import sys,time,torch
sys.path.insert(0,'/h/sglang-qsa/python')
from sglang.srt.layers.moe.qfnmx_cpu_moe import _scale_to_u8
D=torch.device('musa')
shape=(32,4608,160)
raw=torch.empty(shape,dtype=torch.uint8)
raw.fill_(127)
sc=raw.view(torch.float8_e8m0fnu).pin_memory()
print('src pinned',sc.is_pinned(),sc.stride(),flush=True)
for i in range(5):
 t=time.perf_counter();w2d=torch.empty((32*4608,2560),dtype=torch.int8)
 o=_scale_to_u8(w2d,sc.reshape(-1,160)); v=o.view(32,4608,-1)
 conv=(time.perf_counter()-t)*1000
 t=time.perf_counter();d=v.to(D,non_blocking=v.is_pinned()); enq=(time.perf_counter()-t)*1000
 torch.musa.synchronize()
 print(i,'conv ms',conv,'out pin',v.is_pinned(),'same ptr',v.data_ptr()==sc.data_ptr(),'to enqueue ms',enq,flush=True)
