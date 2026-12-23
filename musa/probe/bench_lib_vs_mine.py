"""库 fused_experts vs 我的 moe_prefill，同规模、干净计时。"""
import time

import torch

from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_experts
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.topk import StandardTopKOutput
import sglang.kernels.ops.moe.qfnmx_moe_prefill as mine

dev = "musa"
E, H, I = 512, 2560, 320
T = 4000
torch.manual_seed(0)
w13 = torch.randint(0, 256, (E, 2 * I, H // 2), device=dev, dtype=torch.uint8)
s13 = torch.full((E, 2 * I, H // 32), 127, device=dev, dtype=torch.uint8)
w2 = torch.randint(0, 256, (E, H, I // 2), device=dev, dtype=torch.uint8)
s2 = torch.full((E, H, I // 32), 127, device=dev, dtype=torch.uint8)
x = (torch.randn(T, H, device=dev) * 0.1).to(torch.bfloat16)
ids = torch.randint(0, E, (T, 10), device=dev, dtype=torch.int32)
wts = torch.softmax(torch.randn(T, 10, device=dev), -1).float()

cfg = MoeRunnerConfig(num_experts=E, num_local_experts=E, top_k=10, is_gated=True,
                      activation="silu", routed_scaling_factor=1.0)
tko = StandardTopKOutput(top_k_weights=wts, top_k_ids=ids, router_logits=None)


def run_lib():
    return fused_experts(x, w13, w2, tko, cfg,
                         use_int4_w4a16=True, block_shape=[32, 8],
                         w1_scale=s13, w2_scale=s2)


for name, fn in (("lib", run_lib), ("mine", lambda: mine.moe_prefill(x, wts, ids, w13, s13, w2, s2, E))):
    try:
        out = fn()
        torch.musa.synchronize()
    except Exception as ex:
        print(f"  {name}: FAIL {type(ex).__name__}: {str(ex)[:110]}", flush=True)
        continue
    for _ in range(1):
        fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    R = 5
    for _ in range(R):
        fn()
    torch.musa.synchronize()
    ms = (time.perf_counter() - t0) / R * 1e3
    print(f"  {name:5s} T={T}: {ms:7.2f} ms  -> 48 层 {ms*48/1000:.2f} s", flush=True)
