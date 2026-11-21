"""用 sglang 自己的 w8a8_block_fp8_matmul 跑真实层权重，测实际算力。"""
import time

import torch
from safetensors import safe_open

from sglang.kernels.ops.quantization.fp8_kernel import w8a8_block_fp8_matmul

MD = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
KEY = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
import json

wm = json.load(open(f"{MD}/model.safetensors.index.json"))["weight_map"]
dev = "musa"

with safe_open(f"{MD}/{wm[KEY]}", framework="pt", device="cpu") as f:
    w = f.get_tensor(KEY)
    try:
        sc = f.get_tensor(KEY + "_scale_inv")
    except Exception:
        sc = None
print("weight:", tuple(w.shape), w.dtype, " scale_inv:", None if sc is None else tuple(sc.shape), flush=True)

N, K = w.shape
w8 = w.to(dev)
sc = sc.to(dev) if sc is not None else torch.ones(N // 128, K // 128, device=dev)
M = 13487
x = (torch.randn(M, K, device=dev) * 0.1).to(torch.bfloat16)
fl = 2 * M * N * K


def bench(fn, R=5):
    for _ in range(2):
        fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(R):
        fn()
    torch.musa.synchronize()
    return (time.perf_counter() - t0) / R


try:
    y = w8a8_block_fp8_matmul(x, w8, sc, [128, 128], torch.bfloat16)
    torch.musa.synchronize()
    print("block_fp8 out:", y.shape, y.dtype, flush=True)
    t = bench(lambda: w8a8_block_fp8_matmul(x, w8, sc, [128, 128], torch.bfloat16))
    print(f"sglang block_fp8: {t*1e3:6.2f} ms  {fl/t/1e12:6.1f} TFLOPS", flush=True)
except Exception as ex:
    print(f"block_fp8 FAIL: {type(ex).__name__}: {str(ex)[:200]}", flush=True)

# 对照：把同一权重 dequant 成 bf16 跑 F.linear
wd = w8.float() * sc.repeat_interleave(128, 0).repeat_interleave(128, 1)
wb = wd.to(torch.bfloat16)
t2 = bench(lambda: torch.nn.functional.linear(x, wb))
print(f"bf16 (dequant)  : {t2*1e3:6.2f} ms  {fl/t2/1e12:6.1f} TFLOPS", flush=True)

# 对照：理想 fp8 (_scaled_mm 逐通道)
sa = (wd.abs().amax(dim=1) / 448.0).clamp(min=1e-9)
qw = (wd / sa[:, None]).round().clamp(-448, 448).to(torch.float8_e4m3fn)
sx = (x.float().abs().amax() / 448.0).clamp(min=1e-9)
qx = (x.float() / sx).round().clamp(-448, 448).to(torch.float8_e4m3fn)
t3 = bench(lambda: torch._scaled_mm(qx, qw.t(), scale_a=sx.view(1, 1), scale_b=sa.view(1, N),
                                   out_dtype=torch.bfloat16))
print(f"fp8 _scaled_mm  : {t3*1e3:6.2f} ms  {fl/t3/1e12:6.1f} TFLOPS", flush=True)
print(f"\n⇒ sglang 路径相对 _scaled_mm: {t/t3:.2f}x  (1.0 表示已打满 fp8)", flush=True)
