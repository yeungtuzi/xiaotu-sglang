"""打印 ds41f 两层模型里 MoE 参数的名称/形状/dtype（CPU 专家模式），确定 CPU 前向该读什么。"""
import torch
from sglang.srt.hf_transformers.config import get_config
from sglang.srt.runtime_context import get_context, get_parallel, _parallel_fields
from sglang.srt.server_args import ServerArgs

MODEL = "/h/ds41f-2l"
ctx = get_context()
if getattr(ctx, "_server_args", None) is None:
    sa = ServerArgs(model_path=MODEL)
    sa.tokenizer_path = "/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017"
    sa.quantization = None
    ctx.set_server_args(sa)

from sglang.srt.distributed import init_distributed_environment, initialize_model_parallel
init_distributed_environment(world_size=1, rank=0, local_rank=0,
                             distributed_init_method="tcp://127.0.0.1:29601", backend="gloo")
initialize_model_parallel()

vals = {}
for name in _parallel_fields():
    if name.endswith("_group") or name in ("dist_init_addr", "nccl_port", "gated_launch_port", "load_balance_method", "cp_strategy", "cp_kv_layout", "moe_dense_tp_size"):
        continue
    vals[name] = 1 if name.endswith(("_size", "_world_size", "_max_world_size")) else (False if name.startswith(("enable_", "disable_")) else 0)

cfg = get_config(MODEL, trust_remote_code=True)
from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM
with torch.device("meta"), get_parallel().override(**vals):
    m = DeepseekV4ForCausalLM(cfg, quant_config=None)
print("参数名含 experts 的（前 20）：")
n = 0
for k, v in m.state_dict().items():
    if "experts" in k:
        print(f"  {k:60s} {tuple(v.shape)} {v.dtype}")
        n += 1
        if n >= 20: break
