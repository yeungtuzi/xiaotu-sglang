import torch,time,statistics
D=torch.device('musa'); H,I=5120,2304
def bench(fn,reps=10):
    for _ in range(3): fn()
    torch.musa.synchronize(); ts=[]
    for _ in range(reps):
        t=time.perf_counter(); fn(); torch.musa.synchronize(); ts.append(time.perf_counter()-t)
    return statistics.median(ts)
for N in (4,8,16,32):
  for M in (128,256):
    a=torch.randn(N,M,H,dtype=torch.bfloat16,device=D)
    w13=torch.randn(N,H,2*I,dtype=torch.bfloat16,device=D)
    a2=torch.randn(N,M,I,dtype=torch.bfloat16,device=D)
    w2=torch.randn(N,I,H,dtype=torch.bfloat16,device=D)
    t=bench(lambda: (torch.bmm(a,w13),torch.bmm(a2,w2)))
    flops=N*(2*M*H*2*I+2*M*I*H)
    print(f'N={N:2d} M={M} ms={t*1e3:8.3f} TFLOPS={flops/t/1e12:7.1f}',flush=True)
    del a,w13,a2,w2; torch.musa.empty_cache()
