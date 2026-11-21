"""真实 prefill 规模下跑分块版 fast_moe，检查是否越界/崩溃。"""
import torch, time, importlib.util
d = "musa:0"
spec = importlib.util.spec_from_file_location("fm", "/home/mccuseradmin/s5000/sglang-qsa/python/sglang/kernels/ops/moe/mxfp4_fastmoe.py")
fm = importlib.util.module_from_spec(spec); spec.loader.exec_module(fm)
torch.manual_seed(0)
E, H, I, TOPK, T = 512, 2560, 640, 10, 8192
w13 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device=d)
s13 = torch.randint(119, 123, (E, 2 * I, H // 32), dtype=torch.uint8, device=d)
w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=d)
s2 = torch.randint(119, 123, (E, H, I // 32), dtype=torch.uint8, device=d)
x = torch.randn((T, H), dtype=torch.bfloat16, device=d)
tw = torch.rand((T, TOPK), dtype=torch.float32, device=d)
ti = torch.randint(0, E, (T, TOPK), dtype=torch.int32, device=d)
print("形状 ok，开始跑", flush=True)
for ch in (32, 64, 128, 512):
    out = fm.fast_moe(x, w13, s13, w2, s2, tw, ti, chunk=ch)  # 预热（含 JIT）
    torch.musa.synchronize()
    torch.musa.reset_peak_memory_stats()
    t0 = time.perf_counter()
    out = fm.fast_moe(x, w13, s13, w2, s2, tw, ti, chunk=ch)
    torch.musa.synchronize()
    ms = (time.perf_counter() - t0) * 1e3
    peak = torch.musa.max_memory_allocated() / 1e9
    print(f"chunk={ch}: {ms:.1f} ms  有限={bool(torch.isfinite(out).all())}  "
          f"非零行={int((out.abs().sum(-1) > 0).sum())}/{T} 峰值显存={peak:.2f} GB", flush=True)
print("done")
