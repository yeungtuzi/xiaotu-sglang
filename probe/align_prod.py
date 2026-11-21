"""用生产实际调用的 moe_align_block_size 验证映射完整性。"""
import glob
import json
import os
import sys

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (  # noqa: E402
    moe_align_block_size as prod_align,
)

M = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
P = "/home/mccuseradmin/s5000/probe"
name = "model.language_model.layers.0.mlp.gate.weight"
wm = json.load(open(os.path.join(M, "model.safetensors.index.json")))["weight_map"]
with safe_open(os.path.join(M, wm[name]), framework="pt", device="cpu") as h:
    W = h.get_tensor(name).float().musa()

for rows in (51, 54):
    f = glob.glob(f"{P}/moe_x_{rows}*.pt")[0]
    x = torch.load(f)["x"].float().musa()
    logits = x @ W.T
    _, ti = torch.topk(logits, 10, dim=-1)
    ids = ti.to(torch.int32).contiguous()
    T, K = ids.shape
    sorted_ids, expert_ids, num_post = prod_align(ids, 512, 64)
    n = int(num_post.item())
    si = sorted_ids[:n].cpu()
    totals = T * K
    real = si[(si >= 0) & (si < totals)]
    uniq = torch.unique(real)
    print(f"[{rows} 行] n_post={n} blocks={n//64} 有效槽位={real.numel()} "
          f"去重={uniq.numel()} 期望={totals}")
    dup = real.numel() - uniq.numel()
    print(f"        重复={dup}  {'✓ 完整无重复' if dup == 0 else '✗ 有重复'}")
    # 检查重复的是什么值
    if dup:
        vals, cnts = torch.unique(real, return_counts=True)
        bad = vals[cnts > 1]
        print(f"        重复的 slot 值样例: {bad[:10].tolist()}")
        print(f"        这些值对应的 (token, expert): token={[int(v)//K for v in bad[:5]]} "
              f"expert={[int(ids.flatten()[int(v)]) for v in bad[:5]]}")
