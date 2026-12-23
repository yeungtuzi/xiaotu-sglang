"""逐输出通道 fp8（可后处理缩放）：真实权重 bf16 vs fp8，含 epilogue 成本与精度。"""
import os
import time

import torch

MD = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
OUT = "/home/mccuseradmin/s5000/fp8probe"
os.makedirs(OUT, exist_ok=True)
KEY = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"

from safetensors import safe_open

with safe_open(f"{MD}/model-bf16-00001.safetensors", framework="pt", device="cpu") as f:
    w = f.get_tensor(KEY)
N, K = w.shape
wf = w.float()
scale = (wf.abs().amax(dim=1) / 448.0).clamp(min=1e-9)          # [N] 逐输出通道
q = (wf / scale[:, None]).round().clamp(-448, 448).to(torch.float8_e4m3fn)
deq = q.float() * scale[:, None]
rel = float((deq - wf).abs().mean() / wf.abs().mean())
print(f"per-channel quant mean_rel_err = {rel:.5f}", flush=True)
torch.save({"q": q, "scale": scale, "key": KEY, "mode": "per_channel"},
           f"{OUT}/layer0_qkv_fp8_perchannel.pt")
print("saved", f"{OUT}/layer0_qkv_fp8_perchannel.pt",
      os.path.getsize(f"{OUT}/layer0_qkv_fp8_perchannel.pt") // 2**20, "MiB", flush=True)

dev = "musa"
M = 13487
x = (torch.randn(M, K, device=dev) * 0.1).to(torch.bfloat16)
wb = w.to(dev).to(torch.bfloat16)
qf = q.to(dev)
sc = scale.to(dev)
x8 = x.to(torch.float8_e4m3fn)


def bench(fn, R=5):
    for _ in range(2):
        fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(R):
        fn()
    torch.musa.synchronize()
    return (time.perf_counter() - t0) / R


fl = 2 * M * N * K
t_b = bench(lambda: torch.nn.functional.linear(x, wb))


def fp8_path():
    y = torch.nn.functional.linear(x8, qf)
    return y.float() * sc[None, :]


t_8 = bench(fp8_path)
print(f"bf16        : {t_b*1e3:6.2f} ms  {fl/t_b/1e12:6.1f} TFLOPS", flush=True)
print(f"fp8+epilogue: {t_8*1e3:6.2f} ms  {fl/t_8/1e12:6.1f} TFLOPS  speedup={t_b/t_8:.2f}x", flush=True)

ref = torch.nn.functional.linear(x, wb).float()
got = fp8_path()
rel2 = float((got - ref).abs().max() / ref.abs().max())
relm = float((got - ref).abs().mean() / ref.abs().mean())
print(f"fp8 vs bf16: max_rel={rel2:.4e} mean_rel={relm:.4e}", flush=True)
