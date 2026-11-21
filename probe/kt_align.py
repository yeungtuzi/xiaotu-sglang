"""kt_align.py —— `moe_align_block_size` 契约判据（离线）。

契约（正确实现必须同时满足）：
 1. 每个 (token,k) 槽在 sorted_token_ids[:num_post] 里**恰好出现一次**；
 2. sorted_token_ids 按 expert 升序分组，且每组长度是 block 的整数倍（填充位用哨兵 = M*K）；
 3. 每个 block 的 expert_ids[b] 等于该 block 内所有有效槽的 expert；
 4. num_post 是 block 的整数倍，且 ≤ 分配长度。
做法：真实调用 + 用 topk_ids 自行推导期望布局，逐 block 核对。
用法（容器内）：python3 kt_align.py
"""
import sys

import torch

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (  # noqa: E402
    moe_align_block_size,
)

DEV = "musa"
E, K, BM = 512, 10, 64   # BLOCK_SIZE_M 取生产常见值


def check(M, seed=0, num_experts=E, block=BM):
    g = torch.Generator(device=DEV).manual_seed(seed)
    topk_ids = torch.randint(0, num_experts, (M, K), device=DEV, generator=g, dtype=torch.int32)
    sorted_ids, expert_ids, npost = moe_align_block_size(topk_ids, block, num_experts)
    n = int(npost.item())
    sid = sorted_ids.cpu()
    eids = expert_ids.cpu()
    ns = M * K
    ok = True
    msgs = []
    if n % block:
        ok = False; msgs.append("num_post=%d 不是 block 的整数倍" % n)
    valid = sid[:n][sid[:n] < ns]
    if int(valid.numel()) != ns:
        ok = False; msgs.append("有效槽数=%d != M*K=%d" % (int(valid.numel()), ns))
    if int(torch.unique(valid).numel()) != ns:
        ok = False; msgs.append("有效槽有重复：unique=%d" % int(torch.unique(valid).numel()))
    # 真实 expert 序列（按 layout 顺序）
    flat_exp = topk_ids.reshape(-1).cpu()
    exp_seq = flat_exp[sid[:n][sid[:n] < ns].long()]
    # 分组单调 + block 对齐
    for b in range(n // block):
        seg = exp_seq[b * block:(b + 1) * block]
        seg_valid = seg
        e_b = int(eids[b])
        if seg_valid.numel() and int(seg_valid.min()) != int(seg_valid.max()):
            ok = False; msgs.append("block %d 跨多个 expert: %s" % (b, sorted(set(seg_valid.tolist()))[:4]))
            break
        if seg_valid.numel() and int(seg_valid.min()) != e_b:
            ok = False; msgs.append("block %d expert_ids=%d 但实际 expert=%d" % (b, e_b, int(seg_valid.min())))
            break
    if int(eids[:n // block].min()) < 0:
        # EP 过滤允许 -1，这里不启用
        pass
    # 单调性
    if exp_seq.numel() and bool((exp_seq[1:] < exp_seq[:-1]).any()):
        ok = False; msgs.append("expert 序列非单调（说明排序错）")
    print("M=%3d E=%3d block=%2d num_post=%4d  期望槽=%d  %s %s"
          % (M, num_experts, block, n, ns, "✅" if ok else "❌", "; ".join(msgs[:2])))
    return ok


allok = True
for M in (1, 7, 51, 54, 60, 128, 204, 512, 1024):
    allok &= check(M)
print("== 结论:", "ALIGN 契约全部成立" if allok else "ALIGN 存在契约违反（这是长度相关错误的直接来源）")
