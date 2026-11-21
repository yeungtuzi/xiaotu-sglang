"""hyperconnection 投影 + lm_head：真实权重 bf16 vs fp8（prefill 与 decode 形状）。"""
import time

import torch
from safetensors import safe_open

MD = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
IDX = {
    "hc_down": "model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_down.weight",
    "hc_up": "model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
    "lm_head": "lm_head.weight",
}
import json

wm = json.load(open(f"{MD}/model.safetensors.index.json"))["weight_map"]
dev = "musa"


def bench(fn, R=10):
    for _ in range(3):
        fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(R):
        fn()
    torch.musa.synchronize()
    return (time.perf_counter() - t0) / R


for tag, key in IDX.items():
    try:
        with safe_open(f"{MD}/{wm[key]}", framework="pt", device="cpu") as f:
            w = f.get_tensor(key)
    except Exception as ex:
        print(f"{tag}: load FAIL {str(ex)[:60]}", flush=True)
        continue
    N, K = w.shape
    wf = w.float()
    sa = (wf.abs().amax(dim=1) / 448.0).clamp(min=1e-9)
    q = (wf / sa[:, None]).round().clamp(-448, 448).to(torch.float8_e4m3fn)
    rel = float(((q.float() * sa[:, None]) - wf).abs().mean() / wf.abs().mean())
    wb = w.to(dev).to(torch.bfloat16)
    qd, sd = q.to(dev), sa.to(dev)
    fl = 2 * N * K
    print(f"\n{tag}: {N}x{K}  quant mean_rel={rel:.4f}", flush=True)
    for M in (13487, 1):
        x = (torch.randn(M, K, device=dev) * 0.1).to(torch.bfloat16)
        sx = (x.float().abs().amax() / 448.0).clamp(min=1e-9)
        qx = (x.float() / sx).round().clamp(-448, 448).to(torch.float8_e4m3fn)
        t_b = bench(lambda: torch.nn.functional.linear(x, wb))
        try:
            t_8 = bench(lambda: torch._scaled_mm(qx, qd.t(), scale_a=sx.view(1, 1),
                                                 scale_b=sd.view(1, N), out_dtype=torch.bfloat16))
            print(f"  M={M:6d}  bf16 {t_b*1e6:7.1f} us | fp8 {t_8*1e6:7.1f} us | {t_b/t_8:.2f}x"
                  f" | {fl*M/1e9/t_b/1e3:6.0f} vs {fl*M/1e9/t_8/1e3:6.0f} TFLOPS", flush=True)
        except Exception as ex:
            print(f"  M={M}: fp8 FAIL {str(ex)[:80]}", flush=True)
