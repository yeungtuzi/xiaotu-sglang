"""kt_align2.py —— 用**文档给出的既定例子**判定 align 是否正确（离线，最强的判据）。"""
import sys

import torch

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (  # noqa: E402
    moe_align_block_size,
)

DEV = "musa"


def run(topk, block, E):
    t = torch.tensor(topk, dtype=torch.int32, device=DEV)
    s, e, n = moe_align_block_size(t, block, E)
    n = int(n.item())
    return s[:n].cpu().tolist(), e[: max(1, n // block)].cpu().tolist(), n


print("== 文档既定例子：topk=[[2,3,4],[1,2,4],[1,3,4],[1,2,3]], E=4, block=4")
print("   期望 sorted=[3,6,9,12, 0,4,10,12, 1,7,11,12, 2,5,8,12]  num_post=16")
s, e, n = run([[2, 3, 4], [1, 2, 4], [1, 3, 4], [1, 2, 3]], 4, 4)
print("   实际 sorted=%s" % s)
print("   实际 expert_ids=%s  num_post=%d  %s" % (e, n, "✅" if s == [3,6,9,12,0,4,10,12,1,7,11,12,2,5,8,12] else "❌"))

print()
print("== torch 参考实现对照（随机输入，E=8, block=4, M=6, K=3）")
g = torch.Generator(device="cpu").manual_seed(1)
tk = torch.randint(0, 8, (6, 3), generator=g, dtype=torch.int32)


def ref(topk, block, E):
    flat = topk.reshape(-1)
    num = flat.numel()
    cnt = torch.bincount(flat.long(), minlength=E)
    pad = ((cnt + block - 1) // block) * block
    pcum = torch.cumsum(pad, 0) - pad
    total = int(pad.sum())
    sid = torch.full((total,), num, dtype=torch.int32)
    eids = []
    for ex in range(E):
        idx = (flat == ex).nonzero().flatten().int()
        sid[pcum[ex]:pcum[ex] + idx.numel()] = idx
        for b in range(int(pad[ex]) // block):
            eids.append(ex)
    return sid, eids, total


rs, re_, rn = ref(tk, 4, 8)
s, e, n = run(tk.tolist(), 4, 8)
print("topk=%s" % tk.tolist()[:3])
print("torch   sorted=%s  eids=%s n=%d" % (rs.tolist(), re_, rn))
print("kernel  sorted=%s  eids=%s n=%d" % (s, e, n))
print("判定:", "✅ 一致" if s == rs.tolist() and n == rn and e[:len(re_)] == re_ else "❌ 不一致")

print()
print("== 生产形状：M=51/60, E=512, block=16/32/64/128 的 num_post 与分组单调性")
for block in (16, 32, 64, 128):
    for M in (51, 60):
        g2 = torch.Generator(device=DEV).manual_seed(7)
        topk = torch.randint(0, 512, (M, 10), device=DEV, generator=g2, dtype=torch.int32)
        s, e, n = run(topk.tolist(), block, 512)
        sc = torch.tensor(s)
        flat = topk.reshape(-1).cpu()
        valid = sc[sc < M * 10]
        exp_seq = flat[valid.long()]
        mono = not bool((exp_seq[1:] < exp_seq[:-1]).any()) if exp_seq.numel() > 1 else True
        blk_ok = all(len(set(exp_seq[b * block:(b + 1) * block].tolist())) <= 1
                     for b in range(min(n // block, len(e))))
        print("block=%3d M=%2d num_post=%5d 有效槽=%4d 单调=%s 每block单专家=%s %s"
              % (block, M, n, int(valid.numel()), mono, blk_ok,
                 "✅" if mono and blk_ok and int(valid.numel()) == M * 10 else "❌"))
