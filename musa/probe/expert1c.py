"""单专家单 token 对拍（正确标志 use_int4_w4a16=True）。"""
import json
import os
import sys

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

# use_int4_w4a16 路径会读全局 server args
from sglang.srt.server_args import (  # noqa: E402
    ServerArgs,
    set_global_server_args_for_scheduler,
)

try:
    set_global_server_args_for_scheduler(ServerArgs(model_path=M))
    print("server args 已初始化")
except Exception as _e:
    print("server args 初始化失败:", type(_e).__name__, str(_e)[:120])

from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig  # noqa: E402
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_experts  # noqa: E402
from sglang.srt.layers.moe.topk import StandardTopKOutput  # noqa: E402

P = "/home/mccuseradmin/s5000/probe"
M = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
rd = torch.load(f"{P}/expert1_ref.pt")
x, ref = rd["x"].to("musa"), rd["ref"]
mag = float(ref.abs().max())
print("参考 |y|max =", mag)

PRE = "model.language_model.layers.0.mlp.experts.0."
wm = json.load(open(os.path.join(M, "model.safetensors.index.json")))["weight_map"]
_H = {}


def load(n):
    fn = os.path.join(M, wm[n])
    if fn not in _H:
        _H[fn] = safe_open(fn, framework="pt", device="cpu")
    return _H[fn].get_tensor(n)


g = load(PRE + "gate_proj.weight").to("musa")
u = load(PRE + "up_proj.weight").to("musa")
gs = load(PRE + "gate_proj.weight_scale").to("musa")
us = load(PRE + "up_proj.weight_scale").to("musa")
d = load(PRE + "down_proj.weight").to("musa")
ds = load(PRE + "down_proj.weight_scale").to("musa")

topk_out = StandardTopKOutput(torch.ones(1, 1, device="musa"),
                              torch.zeros(1, 1, dtype=torch.int32, device="musa"),
                              torch.zeros(1, 1, device="musa"))

cands = {
    "cat(gate,up) [1280,1280]": (torch.cat([g, u], 0), torch.cat([gs, us], 0)),
    "cat(up,gate) [1280,1280]": (torch.cat([u, g], 0), torch.cat([us, gs], 0)),
}
for name, (w1, s1) in cands.items():
    for I in (320, 640):
        try:
            cfg = MoeRunnerConfig(num_experts=1, num_local_experts=1, hidden_size=2560,
                                  intermediate_size_per_partition=I, top_k=1,
                                  activation="silu", is_gated=True, inplace=False)
            out = fused_experts(
                hidden_states=x, w1=w1.unsqueeze(0), w2=d.unsqueeze(0),
                topk_output=topk_out, moe_runner_config=cfg,
                use_int4_w4a16=True, w1_scale=s1.unsqueeze(0),
                w2_scale=ds.unsqueeze(0), block_shape=[128, 32])
            dm = float((out.float() - ref.to("musa")).abs().max())
            print(f"  {name:26s} I={I}: |out|max={float(out.abs().max()):.4e} "
                  f"差={dm:.4e} 相对={dm/max(mag,1e-12):.1%} "
                  f"{'✓' if dm <= 0.01*mag else ''}")
        except Exception as e:
            print(f"  {name:26s} I={I}: 失败 {type(e).__name__}: {str(e)[:80]}")
