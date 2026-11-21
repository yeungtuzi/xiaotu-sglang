"""按文档语义实现 moe_align_block_size（torch 版），并用文档示例验证。"""
import torch


def torch_moe_align_block_size(topk_ids, num_experts, block_size):
    T, K = topk_ids.shape
    num_tokens = T * K
    flat = topk_ids.reshape(-1).to(torch.int64)
    # 每个专家的 token 数
    counts = torch.bincount(flat, minlength=num_experts)
    padded = ((counts + block_size - 1) // block_size) * block_size
    num_post = int(padded.sum())
    sorted_ids = torch.full((max(num_post, 1),), num_tokens,
                            dtype=torch.int32, device=topk_ids.device)
    expert_ids = torch.full((num_post // block_size,), -1,
                            dtype=torch.int32, device=topk_ids.device)
    order = torch.argsort(flat, stable=True)          # 按专家分组、组内保序
    sorted_vals = order.to(torch.int32)
    # 每组的写入起点 = 该专家之前所有 padded 之和
    starts = torch.cumsum(padded, 0) - padded
    pos = 0
    for e in range(num_experts):
        c = int(counts[e])
        s = int(starts[e])
        if c:
            sorted_ids[s:s + c] = sorted_vals[pos:pos + c]
            pos += c
        for b in range(s // block_size, (s + int(padded[e])) // block_size):
            expert_ids[b] = e
    return sorted_ids, expert_ids, torch.tensor([num_post], dtype=torch.int32,
                                                device=topk_ids.device)


# 文档示例
ids = torch.tensor([[2, 3, 4], [1, 2, 4], [1, 3, 4], [1, 2, 3]], dtype=torch.int32)
s, e, n = torch_moe_align_block_size(ids, 4, 4)
expect = [3, 6, 9, 12, 0, 4, 10, 12, 1, 7, 11, 12, 2, 5, 8, 12]
got = s[:16].tolist()
print("num_post =", int(n[0]), "(期望 16)")
print("sorted   =", got)
print("expected =", expect)
print("结果:", "✓ 与文档示例一致" if got == expect and int(n[0]) == 16 else "✗ 不一致")
print("expert_ids =", e.tolist(), "(期望 [0,1,2,3])")
