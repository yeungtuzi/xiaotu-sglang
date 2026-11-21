"""用 _scaled_mm（fp8 输入 / bf16 输出）做真实权重对比。"""
import torch

MD = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
KEY = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
print("has _scaled_mm:", hasattr(torch, "_scaled_mm"), flush=True)

from safetensors import safe_open

with safe_open(f"{MD}/model-bf16-00001.safetensors", framework="pt", device="cpu") as f:
    w = f.get_tensor(KEY)
N, K = w.shape
wf = w.float()
sa = (wf.abs().amax(dim=1) / 448.0).clamp(min=1e-9)
qa = (wf / sa[:, None]).round().clamp(-448, 448).to(torch.float8_e4m3fn)

dev = "musa"
M = 13487
x = (torch.randn(M, K, device=dev) * 0.1).to(torch.bfloat16)
sx = (x.float().abs().amax() / 448.0).clamp(min=1e-9)
qx = (x.float() / sx).round().clamp(-448, 448).to(torch.float8_e4m3fn)
wb = w.to(dev).to(torch.bfloat16)
qa_d, sa_d, qx_d = qa.to(dev), sa.to(dev), qx.to(dev)


def bench(fn, R=5):
    for _ in range(2):
        fn()
    torch.musa.synchronize()
    import time
    t0 = time.perf_counter()
    for _ in range(R):
        fn()
    torch.musa.synchronize()
    return (time.perf_counter() - t0) / R


fl = 2 * M * N * K
t_b = bench(lambda: torch.nn.functional.linear(x, wb))


def fp8_mm():
    return torch._scaled_mm(qx_d, qa_d.t(), scale_a=sx, scale_b=sa_d,
                            out_dtype=torch.bfloat16)


try:
    y = fp8_mm()
    torch.musa.synchronize()
    print("scaled_mm out:", y.shape, y.dtype, flush=True)
except Exception as ex:
    print(f"scaled_mm FAIL: {type(ex).__name__}: {str(ex)[:200]}", flush=True)
    raise SystemExit(0)

t_8 = bench(fp8_mm)
print(f"bf16       : {t_b*1e3:6.2f} ms  {fl/t_b/1e12:6.1f} TFLOPS", flush=True)
print(f"fp8 scaled : {t_8*1e3:6.2f} ms  {fl/t_8/1e12:6.1f} TFLOPS  speedup={t_b/t_8:.2f}x", flush=True)

ref = torch.nn.functional.linear(x, wb).float()
got = fp8_mm().float()
print(f"rel max={(got-ref).abs().max()/ref.abs().max():.4e} "
      f"mean={(got-ref).abs().mean()/ref.abs().mean():.4e}", flush=True)
