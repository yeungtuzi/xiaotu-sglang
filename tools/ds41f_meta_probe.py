"""在 meta device 上实例化 fork 的 DeepseekV4ForCausalLM，核对参数名与 checkpoint 键的覆盖率。

不占显存、不读权重；用于在实现 Engram/分层之前，确认架构接线与权重映射是否正确。
"""
import json, re, sys
import torch

from sglang.srt.utils.hf_transformers.config import get_config
from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM

FLAT = "/h/ds41f-flat"
CKPT = "/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017"

from sglang.srt.runtime_context import get_context, get_parallel

_ctx = get_context()
if not getattr(_ctx, "_server_args", None):
    from sglang.srt.server_args import ServerArgs
    _sa = ServerArgs(model_path=FLAT)
    _ctx.set_server_args(_sa)

cfg = get_config(FLAT, trust_remote_code=True)
# 初始化 1-rank 的并行组（probe 只需要名字和形状）
from sglang.srt.distributed import (
    init_distributed_environment,
    initialize_model_parallel,
)
init_distributed_environment(
    world_size=1, rank=0, local_rank=0,
    distributed_init_method="tcp://127.0.0.1:29511", backend="gloo",
)
initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)

with torch.device("meta"), get_parallel().override(
    tp_size=1, tp_rank=0, pp_size=1, pp_rank=0, world_size=1, world_rank=0,

):
    from sglang.srt.layers.quantization.fp8 import Fp8Config
    qc = Fp8Config.from_config(dict(cfg.quantization_config))
    model = DeepseekV4ForCausalLM(cfg, quant_config=qc)

mine = set(model.state_dict().keys())
print("模型参数张量数:", len(mine))

idx = json.load(open(f"{CKPT}/model.safetensors.index.json"))["weight_map"]
ck = set(idx.keys())
print("checkpoint 张量数:", len(ck))


def norm(k: str) -> str:
    k = k.replace("model.", "", 1) if k.startswith("model.") else k
    k = re.sub(r"\.experts\.\d+\.", ".experts.", k)
    return k


mine_n = {norm(k) for k in mine}
ck_n = {norm(k) for k in ck}
only_ck = sorted(ck_n - mine_n)
only_mine = sorted(mine_n - ck_n)
print(f"匹配 {len(mine_n & ck_n)}  仅ckpt {len(only_ck)}  仅模型 {len(only_mine)}")
print("仅 ckpt 的前 12 个:")
for k in only_ck[:12]:
    print("   ", k)
print("仅模型的前 12 个:")
for k in only_mine[:12]:
    print("   ", k)
