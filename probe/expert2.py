"""单专家对拍：试 gate/up 两种顺序 + TP 两半。"""
import json
import os
import sys

M = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler  # noqa: E402

set_global_server_args_for_scheduler(ServerArgs(model_path=M, tp_size=1))
import torch.distributed as dist  # noqa: E402

os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ.setdefault("MASTER_PORT", "29592")
dist.init_process_group("gloo", rank=0, world_size=1)
from sglang.srt.distributed import init_distributed_environment, initialize_model_parallel  # noqa: E402

init_distributed_environment(world_size=1, rank=0, local_rank=0,
                             distributed_init_method="tcp://127.0.0.1:29592", backend="gloo")
initialize_model_parallel(tensor_model_parallel_size=1)
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig  # noqa: E402
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_experts  # noqa: E402
from sglang.srt.layers.moe.topk import StandardTopKOutput  # noqa: E402
from sglang.srt.layers.quantization.mxfp4 import _dequant_mxfp4_to_bf16  # noqa: E402
from sglang.kernels.ops.moe.fused_moe_triton_kernels import set_mxfp4_w4a16  # noqa: E402

set_mxfp4_w4a16(True)

PRE = "model.language_model.layers.0.mlp.experts.0."
wm = json.load(open(os.path.join(M, "model.safetensors.index.json")))["weight_map"]
_H = {}


def load(n):
    fn = os.path.join(M, wm[n])
    if fn not in _H:
        _H[fn] = safe_open(fn, framework="pt", device="cpu")
    return _H[fn].get_tensor(n)


G, U = load(PRE + "gate_proj.weight"), load(PRE + "up_proj.weight")
GS, US = load(PRE + "gate_proj.weight_scale"), load(PRE + "up_proj.weight_scale")
D, DS = load(PRE + "down_proj.weight"), load(PRE + "down_proj.weight_scale")

torch.manual_seed(0)
x = torch.randn(1, 2560, device="musa", dtype=torch.bfloat16) * 0.1
I = 320
Wd_full = _dequant_mxfp4_to_bf16(D.to("musa"), DS.to("musa")).to(torch.bfloat16)  # [2560, 640]

for half in (0, 1):
    sl = slice(half * I, (half + 1) * I)
    g, u = G[sl].to("musa"), U[sl].to("musa")
    gs, us = GS[sl].to("musa"), US[sl].to("musa")
    Wg = _dequant_mxfp4_to_bf16(g, gs).to(torch.bfloat16)
    Wu = _dequant_mxfp4_to_bf16(u, us).to(torch.bfloat16)
    ref = ((torch.nn.functional.silu(x @ Wg.T)) * (x @ Wu.T)) @ Wd_full[:, sl].T
    mag = float(ref.abs().max())
    # 交织：偶数行 = gate，奇数行 = up
    wi = torch.empty_like(g).repeat(2, 1)
    si = torch.empty_like(gs).repeat(2, 1)
    wi[0::2], wi[1::2] = g, u
    si[0::2], si[1::2] = gs, us
    wi2 = torch.empty_like(g).repeat(2, 1)
    si2 = torch.empty_like(gs).repeat(2, 1)
    wi2[0::2], wi2[1::2] = u, g
    si2[0::2], si2[1::2] = us, gs
    for name, w1, s1 in (("[up;gate]", torch.cat([u, g], 0), torch.cat([us, gs], 0)),
                         ("[gate;up]", torch.cat([g, u], 0), torch.cat([gs, us], 0)),
                         ("interleave(g,u)", wi, si),
                         ("interleave(u,g)", wi2, si2)):
        cfg = MoeRunnerConfig(num_experts=1, num_local_experts=1, hidden_size=2560,
                              intermediate_size_per_partition=I, top_k=1,
                              activation="silu", is_gated=True, inplace=False)
        out = fused_experts(hidden_states=x, w1=w1.unsqueeze(0), w2=D.to("musa").unsqueeze(0),
                            topk_output=StandardTopKOutput(
                                torch.ones(1, 1, device="musa"),
                                torch.zeros(1, 1, dtype=torch.int32, device="musa"),
                                torch.zeros(1, 1, device="musa")),
                            moe_runner_config=cfg, use_int4_w4a16=True,
                            w1_scale=s1.unsqueeze(0), w2_scale=DS.to("musa").unsqueeze(0),
                            block_shape=[0, 128])
        dm = float((out.reshape(-1).float() - ref.reshape(-1)).abs().max())
        print(f"  half={half} {name}: |out|max={float(out.abs().max()):.4e} "
              f"差={dm:.4e} 相对={dm/max(mag,1e-12):.1%} {'✓' if dm <= 0.01*mag else ''}")
