import torch
x=torch.empty((32,4608,160),dtype=torch.uint8).view(torch.float8_e8m0fnu)
p=x.pin_memory()
for name,t in [('orig',x),('pinned',p),('slice',p[0:16]),('view',p.view(torch.uint8)),('slice_view',p[0:16].view(torch.uint8)),('contiguous',p.view(torch.uint8).contiguous())]:
 print(name,t.is_pinned(),t.shape,t.stride(),t.data_ptr()==p.data_ptr())
