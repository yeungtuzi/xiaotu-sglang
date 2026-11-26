import os, time, torch, numpy as np
n = 1 << 28  # 1 GiB of float32
a = torch.empty(n, dtype=torch.float32)
b = torch.empty(n, dtype=torch.float32)
a.fill_(1.0); b.fill_(2.0)
torch.set_num_threads(int(os.environ.get("NTH","64")))
# copy bandwidth
t0=time.perf_counter()
for _ in range(3): b.copy_(a)
dt=(time.perf_counter()-t0)/3
print(f"copy: {2*n*4/dt/1e9:.1f} GB/s (r+w) threads={torch.get_num_threads()}")
# numpy read bandwidth
aa = np.ones(n, dtype=np.float32)
t0=time.perf_counter()
for _ in range(3): s = float(aa.sum())
dt=(time.perf_counter()-t0)/3
print(f"numpy sum: {n*4/dt/1e9:.1f} GB/s")
