import torch, time
print('musa', torch.musa.is_available())
raw = torch.randint(0, 256, (4608, 160), dtype=torch.uint8, device='cpu')
sc = raw.view(torch.float8_e8m0fnu)
print('scale', sc.dtype, sc.shape, sc.stride(), sc.is_contiguous())
u = sc.view(torch.uint8)
print('u8-view', u.shape, u.stride(), u.is_contiguous(), 'same_ptr', u.data_ptr()==sc.data_ptr())
for i in range(5):
    t0=time.perf_counter()
    v=sc.view(torch.uint8).view(1,4608,160).to('musa')
    torch.musa.synchronize()
    print(i, (time.perf_counter()-t0)*1e3, v.shape, v.dtype)
