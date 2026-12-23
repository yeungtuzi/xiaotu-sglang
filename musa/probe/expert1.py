"""单专家单 token：torch 参考 vs fused_experts（W4A8/MXFP4 GEMM 数值校验）。"""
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

M = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
PRE = "model.language_model.layers.0.mlp.experts.0."
wm = json.load(open(os.path.join(M, "model.safetensors.index.json")))["weight_map"]
_H = {}


def load(n):
    fn = os.path.join(M, wm[n])
    if fn not in _H:
        _H[fn] = safe_open(fn, framework="pt", device="cpu")
    return _H[fn].get_tensor(n)


g = load(PRE + "gate_proj.weight")      # [640, 1280] uint8
u = load(PRE + "up_proj.weight")
d = load(PRE + "down_proj.weight")      # [2560, 320]
gs = load(PRE + "gate_proj.weight_scale")   # [640, 80]
us = load(PRE + "up_proj.weight_scale")
ds = load(PRE + "down_proj.weight_scale")   # [2560, 20]
print("gate", tuple(g.shape), "up", tuple(u.shape), "down", tuple(d.shape))
print("gs", tuple(gs.shape), "ds", tuple(ds.shape))

# 树里的 torch 参考反量化
from sglang.srt.layers.quantization.mxfp4 import _dequant_mxfp4_to_bf16  # noqa: E402

print("参考函数:", _dequant_mxfp4_to_bf16)

def deq(w, s):
    return _dequant_mxfp4_to_bf16(w.to("musa"), s.to("musa")).to(torch.bfloat16)

Wg, Wu, Wd = deq(g, gs), deq(u, us), deq(d, ds)
print("反量化后:", tuple(Wg.shape), tuple(Wd.shape))

torch.manual_seed(0)
x = (torch.randn(1, 2560, device="musa", dtype=torch.bfloat16) * 0.1)

# torch 参考：silu(gate) * up，再 down
gt = (torch.nn.functional.silu(x @ Wg.T)) * (x @ Wu.T)
ref = gt @ Wd.T
print("torch 参考 |y|max =", float(ref.abs().max()))
torch.save({"x": x.cpu(), "ref": ref.float().cpu(),
            "Wg": Wg.cpu(), "Wu": Wu.cpu(), "Wd": Wd.cpu()}, "/home/mccuseradmin/s5000/probe/expert1_ref.pt")
print("已保存参考结果")
