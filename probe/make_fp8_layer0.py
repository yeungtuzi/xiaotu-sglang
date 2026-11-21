"""把 layer0 的 in_proj_qkv 权重转 fp8（128x128 分块缩放），存独立文件，并做真实权重 bf16 vs fp8 对比。"""
import json
import os
import time

import torch

MD = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
OUT = "/home/mccuseradmin/s5000/fp8probe"
os.makedirs(OUT, exist_ok=True)
KEY = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
SHARD = f"{MD}/model-bf16-00001.safetensors"


def load_bf16(path, key):
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as f:
        return f.get_tensor(key)


w = load_bf16(SHARD, KEY)          # [10240, 2560] bf16
print("weight:", tuple(w.shape), w.dtype, flush=True)

# 128x128 分块量化（e4m3，fp8 最大 448）
BS = 128
N, K = w.shape
wf = w.float()
amax = wf.abs().reshape(N // BS, BS, K // BS, BS).amax(dim=(1, 3))     # [N/128, K/128]
scale = (amax / 448.0).clamp(min=1e-9)                                  # [N/128, K/128]
q = (wf.reshape(N // BS, BS, K // BS, BS) / scale[:, None, :, None]).round().clamp(-448, 448)
q = q.reshape(N, K).to(torch.float8_e4m3fn)
deq = (q.float().reshape(N // BS, BS, K // BS, BS) * scale[:, None, :, None]).reshape(N, K)

rel = float((deq - wf).abs().mean() / wf.abs().mean())
print(f"quant mean_rel_err = {rel:.5f}", flush=True)

# 独立保存（不动原权重）
torch.save({"q": q, "scale": scale, "key": KEY, "block": BS}, f"{OUT}/layer0_qkv_fp8.pt")
print("saved ->", f"{OUT}/layer0_qkv_fp8.pt", os.path.getsize(f"{OUT}/layer0_qkv_fp8.pt") // 2**20, "MiB", flush=True)

dev = "musa"
M = 13487
x = (torch.randn(M, K, device=dev) * 0.1).to(torch.bfloat16)
wb = w.to(dev).to(torch.bfloat16)
qf = q.to(dev)
sc = scale.to(dev)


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
print(f"bf16 (real w): {t_b*1e3:6.2f} ms  {fl/t_b/1e12:6.1f} TFLOPS", flush=True)

x8 = x.to(torch.float8_e4m3fn)
y8 = torch.nn.functional.linear(x8, qf)          # fp8 x fp8 -> fp8 out
t_8 = bench(lambda: torch.nn.functional.linear(x8, qf))
print(f"fp8  (real w): {t_8*1e3:6.2f} ms  {fl/t_8/1e12:6.1f} TFLOPS  speedup={t_b/t_8:.2f}x", flush=True)

# 数值：bf16 参考 vs fp8(带分块尺度) 结果
ref = torch.nn.functional.linear(x, wb).float()
got = y8.float() * sc.repeat_interleave(BS, 0)[None, :]
rel2 = float((got - ref).abs().max() / ref.abs().max())
print(f"fp8 vs bf16 rel_err = {rel2:.4e}", flush=True)
