"""逐阶段定位：gate_up GEMM 的中间结果 vs 参考。"""
import torch
import triton
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import moe_align_block_size
from sglang.kernels.ops.moe.qfnmx_moe_prefill import _moe_gemm_sorted, BM, BN, BK, NW, NS

dev = "musa"
E, H, I = 512, 2560, 320
T, TOPK = 600, 10
torch.manual_seed(0)
w13 = torch.randint(0, 256, (E, 2 * I, H // 2), device=dev, dtype=torch.uint8)
s13 = torch.full((E, 2 * I, H // 32), 127, device=dev, dtype=torch.uint8)
x = (torch.randn(T, H, device=dev) * 0.1).to(torch.bfloat16)
ids = torch.randint(0, E, (T, TOPK), device=dev, dtype=torch.int32)
w13_32 = w13.view(torch.int32)
P = T * TOPK

sorted_ids, expert_ids, num_post = moe_align_block_size(ids, BM, E)
num_post = int(num_post.item()) if torch.is_tensor(num_post) else int(num_post)
nblk = (num_post + BM - 1) // BM
acc = torch.zeros(nblk * BM, 2 * I, device=dev, dtype=torch.float16)
_moe_gemm_sorted[(nblk, triton.cdiv(2 * I, BN))](
    x, w13_32, s13, sorted_ids, expert_ids, acc,
    H, 2 * I, TOPK, BM, BN, BK, P,
    w13_32.stride(0), w13_32.stride(1), s13.stride(0), s13.stride(1),
    num_warps=NW, num_stages=NS,
)
torch.musa.synchronize()

e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], device=dev)
worst = 0.0
shown = 0
for blk in range(4):
    e = int(expert_ids[blk])
    pos = blk * BM + torch.arange(8, device=dev)
    rows = sorted_ids[pos]
    ok = rows < P
    lo = e2m1[(w13[e] & 0xF).long()]
    hi = e2m1[((w13[e] >> 4) & 0xF).long()]
    wd = torch.stack((lo, hi), -1).reshape(2 * I, H).float()
    tok = (rows // TOPK)[ok]
    ref = x[tok].float() @ wd.T
    got = acc[pos[ok]].float()
    d = float((got - ref).abs().max() / (ref.abs().max() + 1e-9))
    worst = max(worst, d)
    if shown < 2:
        print(f"  blk{blk} e={e} n={int(ok.sum())} rel={d:.2e} got[0,:3]={got[0,:3].tolist()} ref[0,:3]={ref[0,:3].tolist()}")
        shown += 1
print("gate_up rel_err =", f"{worst:.3e}")
