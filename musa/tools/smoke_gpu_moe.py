"""对拍 + 计时：GPU prefill 专家路径 vs CPU 路径。"""
import sys, time, types
sys.path.insert(0, "/h/sglang-qsa/python")
import torch
from sglang.srt.layers.moe.qfnmx_cpu_moe import cpu_moe_forward, gpu_moe_forward, gpu_moe_forward_bulk, gpu_moe_forward_pipelined, _GPU_CACHE

dev = "musa:0"
torch.manual_seed(0)
H, I, E, K = 256, 128, 8, 4

def mk_layer(device="cpu"):
    L = types.SimpleNamespace()
    L.layer_id = 0
    L.w13_weight = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device=device)
    L.w2_weight = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=device)
    L.w13_weight_scale_inv = torch.full((E, 2 * I, H // 32, 4), 127, dtype=torch.uint8, device=device).view(torch.int32).squeeze(-1)
    L.w2_weight_scale_inv = torch.full((E, H, I // 32, 4), 127, dtype=torch.uint8, device=device).view(torch.int32).squeeze(-1)
    return L

layer = mk_layer()
T = 8
x = torch.randn(T, H, dtype=torch.bfloat16, device=dev)
ids = torch.randint(0, E, (T, K), dtype=torch.int32, device=dev)
wts = torch.rand(T, K, device=dev)
topk = types.SimpleNamespace(topk_ids=ids, topk_weights=wts)

o_cpu = cpu_moe_forward(layer, x, topk)
import os as _os
o_gpu = (gpu_moe_forward_pipelined if _os.environ.get("SMOKE_PIPE") == "1" else gpu_moe_forward_bulk)(layer, x, topk)
err = (o_cpu - o_gpu).abs().max().item()
rel = err / o_cpu.abs().max().item()
print(f"对拍: max_abs_err={err:.6f} rel={rel:.2e} {'PASS' if rel < 2e-2 else 'FAIL'}")

# 计时：真实维度下的 prefill 吞吐
H2, I2, E2 = 5120, 2304, 384
def mk_big(device="cpu"):
    L = types.SimpleNamespace()
    L.layer_id = 1
    L.w13_weight = torch.randint(0, 256, (E2, 2 * I2, H2 // 2), dtype=torch.uint8, device=device)
    L.w2_weight = torch.randint(0, 256, (E2, H2, I2 // 2), dtype=torch.uint8, device=device)
    L.w13_weight_scale_inv = torch.full((E2, 2 * I2, H2 // 32, 4), 127, dtype=torch.uint8, device=device).view(torch.int32).squeeze(-1)
    L.w2_weight_scale_inv = torch.full((E2, H2, I2 // 32, 4), 127, dtype=torch.uint8, device=device).view(torch.int32).squeeze(-1)
    return L

big = mk_big()
import os
for T2 in tuple(int(x) for x in os.environ.get("SMOKE_TS", "1024").split(",")):
    xb = torch.randn(T2, H2, dtype=torch.bfloat16, device=dev)
    ib = torch.randint(0, E2, (T2, 6), dtype=torch.int32, device=dev)
    wb = torch.rand(T2, 6, device=dev)
    tb = types.SimpleNamespace(topk_ids=ib, topk_weights=wb)
    _GPU_CACHE.clear()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    (gpu_moe_forward_pipelined if os.environ.get("SMOKE_PIPE") == "1" else gpu_moe_forward_bulk)(big, xb, tb)
    torch.musa.synchronize()
    dt = time.perf_counter() - t0
    uniq = len(torch.unique(ib).tolist())
    tag = f"stage={os.environ.get('QFNMX_GPU_PREFILL_STAGE','1')} chunk={os.environ.get('QFNMX_GPU_PREFILL_CHUNK','32')}"
    print(f"T={T2:5d} {tag} uniq={uniq:4d}  time={dt*1000:8.1f} ms  "
          f"=> {T2/dt:8.1f} tok/s/层  (40 层: {T2/(dt*40):6.1f} tok/s)")
