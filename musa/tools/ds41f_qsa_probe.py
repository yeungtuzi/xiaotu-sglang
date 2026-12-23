"""在 qsa（较新的 MUSA sglang 树）上探测 ds41f：config 加载 + meta device 建模。"""
import json, re, sys
import torch

from sglang.srt.hf_transformers.config import get_config
from transformers import AutoConfig

MODEL = "/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017"
FLAT = "/h/ds41f-flat"

for path in (MODEL, FLAT):
    try:
        c = get_config(path, trust_remote_code=True)
        print(f"[config] {path} -> {type(c).__name__} model_type={getattr(c,'model_type',None)} "
              f"layers={getattr(c,'num_hidden_layers',None)} hidden={getattr(c,'hidden_size',None)}")
        cfg = c
        break
    except Exception as e:
        print(f"[config] {path} FAIL: {type(e).__name__}: {str(e)[:160]}")

else:
    sys.exit(1)

from sglang.srt.runtime_context import get_context, get_parallel
ctx = get_context()
if getattr(ctx, "_server_args", None) is None:
    from sglang.srt.server_args import ServerArgs
    _sa = ServerArgs(model_path=MODEL)
    try:
        _sa.tokenizer_path = MODEL
    except Exception:
        pass
    ctx.set_server_args(_sa)

from sglang.srt.distributed import init_distributed_environment, initialize_model_parallel
init_distributed_environment(world_size=1, rank=0, local_rank=0,
                            distributed_init_method="tcp://127.0.0.1:29521", backend="gloo")
initialize_model_parallel()

from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM
from sglang.srt.runtime_context import _parallel_fields
_vals = {}
for name in _parallel_fields():
    if name.endswith("_size") or name.endswith("_world_size") or name.endswith("_max_world_size"):
        _vals[name] = 1
    elif name.endswith("_rank"):
        _vals[name] = 0
    elif name.startswith("enable_") or name.startswith("disable_"):
        _vals[name] = False

def _ovr(**kw):
    from sglang.srt.runtime_context import get_parallel as _gp
    return _gp().override(**{**_vals, **kw})

with torch.device("meta"), _ovr(tp_size=1, tp_rank=0, pp_size=1, pp_rank=0,
                                attn_tp_size=1, attn_tp_rank=0, moe_tp_size=1, moe_tp_rank=0,
                                moe_ep_size=1, moe_ep_rank=0, dp_size=1, dp_rank=0,
                                attn_dp_size=1, attn_dp_rank=0):
    model = DeepseekV4ForCausalLM(cfg, quant_config=None)

mine = set(model.state_dict().keys())
idx = json.load(open(f"{MODEL}/model.safetensors.index.json"))["weight_map"]
ck = set(idx.keys())
def norm(k):
    k = k[6:] if k.startswith("model.") else k
    return re.sub(r"\.experts\.\d+\.", ".experts.", k)
mn = {norm(k) for k in mine}; cn = {norm(k) for k in ck}
print("参数张量:", len(mine), " ckpt:", len(ck), " 匹配:", len(mn & cn))
print("仅 ckpt 前 8:", sorted(cn - mn)[:8])
print("仅模型前 8:", sorted(mn - cn)[:8])
