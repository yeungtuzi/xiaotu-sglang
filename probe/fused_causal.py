"""fused_experts 的布局无关性：同一 x 的 51 行，配 51 vs 54 行陪跑。"""
import json
import os
import sys

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_experts  # noqa: E402

M = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
P = "/home/mccuseradmin/s5000/probe"
PRE = "model.language_model.layers.0.mlp."
wm = json.load(open(os.path.join(M, "model.safetensors.index.json")))["weight_map"]
_H = {}


def load(name):
    fn = os.path.join(M, wm[name])
    if fn not in _H:
        _H[fn] = safe_open(fn, framework="pt", device="cpu")
    return _H[fn].get_tensor(name)


E, I2, K = 512, 1280, 2560
I2D = 320
print("加载专家权重（uint8 打包）...")
w13 = torch.stack([load(PRE + f"experts.{e}.gate_proj.weight") for e in range(4)])
w2 = torch.stack([load(PRE + f"experts.{e}.down_proj.weight") for e in range(4)])
s13 = torch.stack([load(PRE + f"experts.{e}.gate_proj.weight_scale") for e in range(4)])
s2 = torch.stack([load(PRE + f"experts.{e}.down_proj.weight_scale") for e in range(4)])
print("w13", tuple(w13.shape), w13.dtype, " w2", tuple(w2.shape), " s13", tuple(s13.shape))
print("（只用 4 个专家做布局无关性测试）")

from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig  # noqa: E402
import dataclasses  # noqa: E402

fields = {f.name: f for f in dataclasses.fields(MoeRunnerConfig)} if dataclasses.is_dataclass(MoeRunnerConfig) else {}
print("MoeRunnerConfig 字段:", list(fields)[:14])
