import os, time, torch, numpy as np
torch.set_num_threads(int(os.environ.get("NTH", "8")))
E2M1 = [0.0,0.5,1.0,1.5,2.0,3.0,4.0,6.0]
LUT = np.array(E2M1 + [-x for x in E2M1], dtype=np.float32)
rows, cols = 2304, 5120
w8 = torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8)
sc = torch.randint(120, 132, (rows, cols // 32), dtype=torch.uint8)
lut_t = torch.tensor(LUT, dtype=torch.float32)

def cur(w8, sc):
    b = w8
    lo_v = lut_t[(b & 0x0F).long()]
    hi_v = lut_t[(b >> 4).long()]
    out = torch.empty(rows, cols, dtype=torch.float32)
    out[:, 0::2] = lo_v
    out[:, 1::2] = hi_v
    s = torch.pow(2.0, sc.to(torch.float32) - 127)
    out = out.view(rows, -1, 32) * s.unsqueeze(-1)
    return out.view(rows, cols).to(torch.bfloat16)

def stack_v(w8, sc):
    b = w8
    lo_v = lut_t[(b & 0x0F).long()]
    hi_v = lut_t[(b >> 4).long()]
    out = torch.stack((lo_v, hi_v), dim=-1).reshape(rows, cols)
    s = torch.pow(2.0, sc.to(torch.float32) - 127)
    out = out.view(rows, -1, 32) * s.unsqueeze(-1)
    return out.view(rows, cols).to(torch.bfloat16)

def np_v(w8, sc):
    a = w8.numpy()
    lo = LUT[a & 0x0F]
    hi = LUT[a >> 4]
    out = np.empty((rows, cols), dtype=np.float32)
    out[:, 0::2] = lo
    out[:, 1::2] = hi
    s = np.exp2(sc.numpy().astype(np.int32) - 127).astype(np.float32)
    out = out.reshape(rows, -1, 32) * s[..., None]
    return torch.from_numpy(out.reshape(rows, cols)).to(torch.bfloat16)

for name, fn in (("cur", cur), ("stack", stack_v), ("numpy", np_v)):
    fn(w8, sc); t0 = time.perf_counter()
    for _ in range(3): r = fn(w8, sc)
    dt = (time.perf_counter() - t0) / 3
    print(f"{name}: {dt*1000:.1f} ms  (threads={torch.get_num_threads()})")
