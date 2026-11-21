"""用真实 topk_ids 验证 jit align 的正确性。"""
import glob
import sys

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
import torch  # noqa: E402

from sglang.jit_kernel.moe_align import moe_align_block_size as jit_align  # noqa: E402

E, BS = 512, 64


def check(f, tag):
    ids = torch.load(f)["topk_ids"].to("musa").to(torch.int32).contiguous()
    T, K = ids.shape
    maxpad = T * K + (E + 1) * (BS - 1)
    s = torch.empty(maxpad, dtype=torch.int32, device="musa")
    e = torch.empty((maxpad + BS - 1) // BS, dtype=torch.int32, device="musa")
    n = torch.empty(1, dtype=torch.int32, device="musa")
    cs = torch.empty(E + 2, dtype=torch.int32, device="musa")
    jit_align(ids, E + 1, BS, s, e, n, cs, True)
    np = int(n.item())
    si = s[:np]
    total = T * K
    real = si[(si >= 0) & (si < total)]
    uniq = torch.unique(real)
    dup = real.numel() - uniq.numel()
    cnt = torch.bincount(ids.reshape(-1).long(), minlength=E)
    print(f"[{tag}] T={T} n_post={np} blocks={np//BS}")
    print(f"      真实槽位={total} 有效={real.numel()} 去重={uniq.numel()} 重复={dup}")
    print(f"      每专家 token 数: max={int(cnt.max())} (BLOCK={BS})  "
          f"需要块数={int(((cnt + BS - 1)//BS).sum())}")
    bad = 0
    for b in range(np // BS):
        ex = int(e[b])
        blk = si[b*BS:(b+1)*BS]
        blk = blk[(blk >= 0) & (blk < total)]
        if blk.numel() == 0:
            continue
        exps = ids.reshape(-1)[blk.long()].cpu()
        if not bool((exps == ex).all()):
            bad += 1
    print(f"      块-专家不匹配的块数 = {bad}/{np//BS}   "
          f"{'✓' if dup == 0 and bad == 0 else '✗'}")


for f in sorted(glob.glob("/home/mccuseradmin/s5000/probe/fe_51_19*.pt"))[:1]:
    check(f, "真实 51 行")
for f in sorted(glob.glob("/home/mccuseradmin/s5000/probe/fe_54_24*.pt"))[:1]:
    check(f, "真实 54 行")
