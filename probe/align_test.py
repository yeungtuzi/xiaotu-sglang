"""moe_align_block_size vs torch 参考（真实 topk_ids）。"""
import glob
import json
import os
import sys

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

M = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
P = "/home/mccuseradmin/s5000/probe"
wm = json.load(open(os.path.join(M, "model.safetensors.index.json")))["weight_map"]
name = "model.language_model.layers.0.mlp.gate.weight"
with safe_open(os.path.join(M, wm[name]), framework="pt", device="cpu") as f:
    W = f.get_tensor(name).float()

yf = sorted(glob.glob(f"{P}/moe_y_*.pt"), key=os.path.getmtime)[-1]
x = torch.load(yf.replace("moe_y_", "moe_x_"))["x"].float().musa()
logits = x @ W.musa().T
tw, ti = torch.topk(logits, 10, dim=-1)
ids = ti.to(torch.int32).contiguous()
T, K = ids.shape
E = 512
BLOCK = 64

from sglang.kernels.ops.moe import moe_align_block_size  # noqa: E402

max_pad = T * K + E * BLOCK
sorted_ids = torch.empty(max_pad, dtype=torch.int32, device=ids.device)
expert_ids = torch.empty(max_pad // BLOCK + 1, dtype=torch.int32, device=ids.device)
num_post = torch.zeros(1, dtype=torch.int32, device=ids.device)
cumsum = torch.zeros(E + 1, dtype=torch.int32, device=ids.device)
moe_align_block_size(ids, E, BLOCK, sorted_ids, expert_ids, num_post, cumsum, False)
n = int(num_post.item())
print(f"T={T} K={K} E={E} BLOCK={BLOCK} num_tokens_post_pad={n}")

# torch 参考：统计每个 expert 的 token 数
flat = ids.flatten()
cnt = torch.bincount(flat.long(), minlength=E)
padded = ((cnt + BLOCK - 1) // BLOCK) * BLOCK
ref_total = int(padded.sum()) + E * BLOCK
print(f"参考 num_tokens_post_pad={ref_total}  一致={'✓' if ref_total == n else '✗'}")

# 校验每个 block 的 expert 归属与内容
si = sorted_ids[:n].cpu()
ei = expert_ids[:n // BLOCK].cpu()
bad = 0
for b in range(n // BLOCK):
    e = int(ei[b])
    blk = si[b * BLOCK:(b + 1) * BLOCK]
    real = blk[blk < T * K]
    if real.numel() == 0:
        continue
    toks = real // K
    exps = ids.flatten()[real.long()].cpu()
    if not bool((exps == e).all()):
        bad += 1
        if bad <= 3:
            print(f"  block {b}: expert_ids={e} 但块内实际专家={exps.unique().tolist()}")
print(f"块归属错误的 block 数: {bad}/{n // BLOCK}")
