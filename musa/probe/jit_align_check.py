"""检查 jit 版 moe_align_block_size 的块-专家一致性与映射完整性（51/54 行）。"""
import sys

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
import torch  # noqa: E402

from sglang.jit_kernel.moe_align import moe_align_block_size as jit_align  # noqa: E402

E, BS = 512, 64
torch.manual_seed(0)

for T in (51, 54):
    ids = torch.randint(0, E, (T, 10), device="musa", dtype=torch.int32)
    total0 = ids.numel()
    maxpad = total0 + (E + 1) * (BS - 1)
    s = torch.empty(maxpad, dtype=torch.int32, device="musa")
    e = torch.empty((maxpad + BS - 1) // BS, dtype=torch.int32, device="musa")
    n = torch.empty(1, dtype=torch.int32, device="musa")
    cs = torch.empty(E + 2, dtype=torch.int32, device="musa")
    jit_align(ids, E + 1, BS, s, e, n, cs, True)
    np = int(n.item())
    si = s[:np]
    ei = e[:np // BS]
    total = T * 10
    real = si[(si >= 0) & (si < total)]
    uniq = torch.unique(real)
    dup = real.numel() - uniq.numel()
    # 块-专家一致性
    bad = 0
    for b in range(np // BS):
        ex = int(ei[b])
        blk = si[b * BS:(b + 1) * BS]
        blk = blk[(blk >= 0) & (blk < total)]
        if blk.numel() == 0:
            continue
        exps = ids.reshape(-1)[blk.long()].cpu()
        if not bool((exps == ex).all()):
            bad += 1
    print(f"[T={T}] n_post={np} blocks={np//BS} 有效={real.numel()} 去重={uniq.numel()} "
          f"重复={dup} 块专家错={bad}  "
          f"{'✓' if dup == 0 and bad == 0 else '✗'}")
