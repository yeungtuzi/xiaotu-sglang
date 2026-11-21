"""检查 moe_align_block_size 的输出语义。"""
import torch
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import moe_align_block_size

dev = "musa"
E, T, TOPK, BM = 512, 40, 10, 128
ids = torch.randint(0, 8, (T, TOPK), device=dev, dtype=torch.int32)   # 只用 8 个专家
s, e, n = moe_align_block_size(ids, BM, E)
n = int(n.item()) if torch.is_tensor(n) else int(n)
print("P =", T * TOPK, " num_post =", n, " blocks =", (n + BM - 1) // BM)
print("sorted[:12] =", s[:12].tolist())
print("sorted stats: min=%d max=%d" % (int(s.min()), int(s.max())))
print("expert_ids[:8] =", e[:8].tolist())
# 校验：sorted 里的有效项（< P）是否恰好是 pair 索引的一个排列
P = T * TOPK
valid = s[s < P]
print("valid count =", valid.numel(), " unique =", int(torch.unique(valid).numel()))
print("first block 的 pair->expert 一致性:",
      all(int(ids.reshape(-1)[int(s[i])]) == int(e[0]) for i in range(min(BM, 8)) if int(s[i]) < P))
