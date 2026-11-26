import torch
expected=160
raw=torch.empty((32,4608,expected,4),dtype=torch.uint8,pin_memory=True)
raw[...,0]=127
s=raw.view(torch.int32).squeeze(-1)
u=s.view(torch.uint8)
o=u.view(32*4608,expected,4)[...,0].contiguous()
print('src',s.dtype,s.is_pinned(),'view u8',u.is_pinned(),u.shape,'column',o.is_pinned(),o.shape)
