"""单专家单 token 对拍：正确构造 w1 = [up[:320]; gate[:320]]。"""
import json
import os
import sys

M = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler  # noqa: E402

sa = ServerArgs(model_path=M, tp_size=1)
set_global_server_args_for_scheduler(sa)
import torch.distributed as dist  # noqa: E402

os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29591")
dist.init_process_group("gloo", rank=0, world_size=1)
from sglang.srt.distributed import (  # noqa: E402
    init_distributed_environment,
    initialize_model_parallel,
)

init_distributed_environment(
    world_size=1, rank=0, local_rank=0,
    distributed_init_method=f"tcp://127.0.0.1:{os.environ['MASTER_PORT']}",
    backend="gloo",
)
initialize_model_parallel(tensor_model_parallel_size=1)
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig  # noqa: E402
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_experts  # noqa: E402
from sglang.srt.layers.moe.topk import StandardTopKOutput  # noqa: E402
from sglang.srt.layers.quantization.mxfp4 import _dequant_mxfp4_to_bf16  # noqa: E402
from sglang.kernels.ops.moe.fused_moe_triton_kernels import (  # noqa: E402
    set_mxfp4_w4a16,
)

set_mxfp4_w4a16(True)   # 生产同款：走 MXFP4 解包，而不是 GPTQ int4
print("set_mxfp4_w4a16(True) 已设置")

PRE = "model.language_model.layers.0.mlp.experts.0."
wm = json.load(open(os.path.join(M, "model.safetensors.index.json")))["weight_map"]
_H = {}


def load(n):
    fn = os.path.join(M, wm[n])
    if fn not in _H:
        _H[fn] = safe_open(fn, framework="pt", device="cpu")
    return _H[fn].get_tensor(n)


I = 320
g = load(PRE + "gate_proj.weight")[:I].to("musa")
u = load(PRE + "up_proj.weight")[:I].to("musa")
gs = load(PRE + "gate_proj.weight_scale")[:I].to("musa")
us = load(PRE + "up_proj.weight_scale")[:I].to("musa")
d = load(PRE + "down_proj.weight").to("musa")
ds = load(PRE + "down_proj.weight_scale").to("musa")
print("g/u", tuple(g.shape), "d", tuple(d.shape))

torch.manual_seed(0)
x = (torch.randn(1, 2560, device="musa", dtype=torch.bfloat16) * 0.1)
Wg = _dequant_mxfp4_to_bf16(g, gs).to(torch.bfloat16)
Wu = _dequant_mxfp4_to_bf16(u, us).to(torch.bfloat16)
Wd = _dequant_mxfp4_to_bf16(d, ds).to(torch.bfloat16)          # [2560, 640]
ref = ((torch.nn.functional.silu(x @ Wg.T)) * (x @ Wu.T)) @ Wd[:, :I].T
print("torch 参考 |y|max =", float(ref.abs().max()))

w1 = torch.cat([u, g], 0)      # [up; gate] => [640, 1280]
s1 = torch.cat([us, gs], 0)
topk_out = StandardTopKOutput(torch.ones(1, 1, device="musa"),
                              torch.zeros(1, 1, dtype=torch.int32, device="musa"),
                              torch.zeros(1, 1, device="musa"))
cfg = MoeRunnerConfig(num_experts=1, num_local_experts=1, hidden_size=2560,
                      intermediate_size_per_partition=I, top_k=1,
                      activation="silu", is_gated=True, inplace=False)
out = fused_experts(hidden_states=x, w1=w1.unsqueeze(0), w2=d.unsqueeze(0),
                    topk_output=topk_out, moe_runner_config=cfg,
                    use_int4_w4a16=True, w1_scale=s1.unsqueeze(0),
                    w2_scale=ds.unsqueeze(0), block_shape=[0, 128])
dm = float((out.reshape(-1).float() - ref.reshape(-1)).abs().max())
mag = float(ref.abs().max())
print(f"kernel |out|max={float(out.abs().max()):.4e}")
print(f"最大差={dm:.4e}  相对={dm/max(mag,1e-12):.1%}  {'✓ 单专家正确' if dm <= 0.01*mag else '✗ 单专家也有错'}")
