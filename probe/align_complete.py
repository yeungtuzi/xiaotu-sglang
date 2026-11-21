"""验证 moe_align_block_size 的 token→block 映射是否完整且无重复（51 行 vs 54 行）。"""
import glob
import sys

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
import torch  # noqa: E402

from sglang.kernels.ops.moe import moe_align_block_size  # noqa: E402

E, BS = 512, 64
P = "/home/mccuseradmin/s5000/probe"


def run(rows, tag):
    f = glob.glob(f"{P}/moe_x_{rows}*.pt")[0]
    x = torch.load(f)["x"].float().musa()
    router_name = "model.language_model.layers.0.mlp.gate.weight"
    import json
    import os

    from safetensors import safe_open
    M = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
    wm = json.load(open(os.path.join(M, "model.safetensors.index.json")))["weight_map"]
    with safe_open(os.path.join(M, wm[router_name]), framework="pt", device="cpu") as h:
        W = h.get_tensor(router_name).float()
    logits = x @ W.musa().T
    _, ti = torch.topk(logits, 10, dim=-1)
    ids = ti.to(torch.int32).contiguous()
    T, K = ids.shape
    max_pad = T * K + E * BS
    sorted_ids = torch.empty(max_pad, dtype=torch.int32, device=ids.device)
    expert_ids = torch.empty(max_pad // BS + 1, dtype=torch.int32, device=ids.device)
    num_post = torch.zeros(1, dtype=torch.int32, device=ids.device)
    cumsum = torch.zeros(E + 1, dtype=torch.int32, device=ids.device)
    moe_align_block_size(ids, E, BS, sorted_ids, expert_ids, num_post, cumsum, False)
    n = int(num_post.item())
    si = sorted_ids[:n].cpu()
    real = si[(si >= 0) & (si < T * K)]
    uniq = torch.unique(real)
    print(f"[{tag}] T={T} n_post={n} blocks={n//BS} "
          f"有效槽位={real.numel()} 去重={uniq.numel()} 期望={T*K}")
    missing = (T * K) - uniq.numel()
    dup = real.numel() - uniq.numel()
    print(f"      缺失={missing} 重复={dup}  {'✓ 完整' if missing == 0 and dup == 0 else '✗ 不完整/重复'}")
    return n, missing, dup


run(51, "51 行")
run(54, "54 行")
