"""对比分块版与 v1 版 fast_moe 的数值一致性（独立于服务）。"""
import torch, sys, importlib.util
d = "musa:0"

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

v1 = load("/home/mccuseradmin/s5000/probe/mxfp4_fastmoe.py", "fm_v1")
v2 = load("/home/mccuseradmin/s5000/sglang-qsa/python/sglang/kernels/ops/moe/mxfp4_fastmoe.py", "fm_v2")

torch.manual_seed(0)
E, H, I, TOPK = 32, 256, 64, 4
w13 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device=d)
s13 = torch.randint(119, 123, (E, 2 * I, H // 32), dtype=torch.uint8, device=d)
w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=d)
s2 = torch.randint(119, 123, (E, H, I // 32), dtype=torch.uint8, device=d)
for T in (1, 4, 64):
    x = torch.randn((T, H), dtype=torch.bfloat16, device=d)
    tw = torch.rand((T, TOPK), dtype=torch.float32, device=d)
    ti = torch.randint(0, E, (T, TOPK), dtype=torch.int32, device=d)
    a = v1.fast_moe(x, w13, s13, w2, s2, tw, ti)
    torch.musa.synchronize()
    for ch in (8, 32):
        b = v2.fast_moe(x, w13, s13, w2, s2, tw, ti, chunk=ch)
        torch.musa.synchronize()
        diff = (a.float() - b.float()).abs().max().item()
        print(f"T={T} chunk={ch}: max|diff|={diff:.4e}  {'OK' if diff < 1e-2 else 'MISMATCH'}", flush=True)
print("done")
