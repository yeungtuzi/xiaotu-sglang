"""测 nibble 顺序：用自定义反量化（低-高 vs 高-低）与 kernel 对比。"""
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
os.environ.setdefault("MASTER_PORT", "29593")
dist.init_process_group("gloo", rank=0, world_size=1)
from sglang.srt.distributed import init_distributed_environment, initialize_model_parallel  # noqa: E402

init_distributed_environment(world_size=1, rank=0, local_rank=0,
                             distributed_init_method="tcp://127.0.0.1:29593", backend="gloo")
initialize_model_parallel(tensor_model_parallel_size=1)
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig  # noqa: E402
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_experts  # noqa: E402
from sglang.srt.layers.moe.topk import StandardTopKOutput  # noqa: E402
from sglang.kernels.ops.moe.fused_moe_triton_kernels import (  # noqa: E402
    _mxfp4_lut,
    set_mxfp4_w4a16,
)

set_mxfp4_w4a16(True)
LUT = _mxfp4_lut("musa").float()
PRE = "model.language_model.layers.0.mlp.experts.0."
wm = json.load(open(os.path.join(M, "model.safetensors.index.json")))["weight_map"]
_H = {}


def load(n):
    fn = os.path.join(M, wm[n])
    if fn not in _H:
        _H[fn] = safe_open(fn, framework="pt", device="cpu")
    return _H[fn].get_tensor(n)


def deq(packed, scale, hi_first):
    """packed [N, K/2] uint8, scale [N, K/32] -> [N, K]"""
    p = packed.to("musa").long()
    lo, hi = p & 0xF, (p >> 4) & 0xF
    a = LUT[hi] if hi_first else LUT[lo]
    b = LUT[lo] if hi_first else LUT[hi]
    v = torch.stack([a, b], dim=-1).reshape(p.shape[0], -1)      # [N, K]
    s = (scale.to("musa").long() << 23).to(torch.int32).view(torch.float32)  # e8m0
    s = s.repeat_interleave(32, dim=-1)                           # [N, K]
    return (v * s).to(torch.bfloat16)


G, U = load(PRE + "gate_proj.weight"), load(PRE + "up_proj.weight")
GS, US = load(PRE + "gate_proj.weight_scale"), load(PRE + "up_proj.weight_scale")
D, DS = load(PRE + "down_proj.weight"), load(PRE + "down_proj.weight_scale")

torch.manual_seed(0)
x = torch.randn(1, 2560, device="musa", dtype=torch.bfloat16) * 0.1
I = 320
for hi_first in (False, True):
    g, u = G[:I], U[:I]
    Wg = deq(g, GS[:I], hi_first)
    Wu = deq(u, US[:I], hi_first)
    Wd = deq(D, DS, hi_first)[:, :I]
    ref = ((torch.nn.functional.silu(x @ Wg.T)) * (x @ Wu.T)) @ Wd.T
    mag = float(ref.abs().max())
    for name, w1, s1 in (("[up;gate]", torch.cat([u, g], 0).to("musa"), torch.cat([US[:I], GS[:I]], 0).to("musa")),
                         ("[gate;up]", torch.cat([g, u], 0).to("musa"), torch.cat([GS[:I], US[:I]], 0).to("musa"))):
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
        print(f"  hi_first={hi_first} {name}: 差={dm:.4e} 相对={dm/max(mag,1e-12):.1%} "
              f"{'✓' if dm <= 0.01*mag else ''}")
