"""验证：import torch 后立刻换分配器是否可行（不先分配任何东西）。"""
import torch
alloc = torch.musa.MUSAPluggableAllocator("/home/mccuseradmin/s5000/arena_alloc/arena_alloc.so", "my_malloc", "my_free")
try:
    torch.musa.change_current_allocator(alloc)
    print("SWAP OK")
except Exception as e:
    print("SWAP FAIL:", str(e).splitlines()[0][:100])
