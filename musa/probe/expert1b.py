"""单专家单 token 对拍：fused_experts vs torch 参考。"""
import dataclasses
import json
import os
import sys

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig  # noqa: E402
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_experts  # noqa: E402
from sglang.srt.layers.moe.topk import StandardTopKOutput  # noqa: E402

P = "/home/mccuseradmin/s5000/probe"
ref_data = torch.load(f"{P}/expert1_ref.pt")
x, ref = ref_data["x"].to("musa"), ref_data["ref"]
print("参考 |y|max =", float(ref.abs().max()))

M = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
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

tw = torch.zeros(1, 1, dtype=torch.float32, device="musa")
ti = torch.zeros(1, 1, dtype=torch.int32, device="musa")
topk_out = StandardTopKOutput(tw, ti, torch.zeros(1, 1, device="musa"))
cfg = MoeRunnerConfig(num_experts=1, num_local_experts=1, hidden_size=2560,
                     intermediate_size_per_partition=640, top_k=1,
                     activation="silu", is_gated=True, inplace=False)

for name, w1 in (("concat(2I=1280)", torch.cat([g, u], 0)),
                 ("concat(up,gate)", torch.cat([u, g], 0))):
    for blk in ([128, 128], [128, 32]):
        try:
            out = fused_experts(
                hidden_states=x, w1=w1.unsqueeze(0), w2=d.unsqueeze(0),
                topk_output=topk_out, moe_runner_config=cfg,
                use_fp8_w8a8=True,
                w1_scale=torch.cat([gs, us], 0).unsqueeze(0),
                w2_scale=ds.unsqueeze(0), block_shape=blk)
            dmax = float((out.float() - ref.to("musa")).abs().max())
            mag = float(ref.abs().max())
            print(f"  {name:18s} blk={blk}: |out|max={float(out.abs().max()):.4e} "
                  f"最大差={dmax:.4e}  相对={dmax/max(mag,1e-12):.1%}")
        except Exception as e:
            print(f"  {name:18s} blk={blk}: 失败 {type(e).__name__}: {str(e)[:90]}")
