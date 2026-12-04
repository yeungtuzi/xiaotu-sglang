"""QFNMX：capture-safe 的单行 top-k（decode 用）。

生产用的 ``fast_topk`` 是为"多行、小 topk"设计的 radix-select；
bs=1、k=512/1024 时实测 206 µs/层，比整段 ``torch.sort``（35 µs）还慢 6 倍。

本实现：
* 单 program、BLOCK_N 覆盖全序列（2048），值全在片上；
* 长度从**设备张量**读，不做 host 同步；输出**预分配**传入 ⇒ 可进 CUDA 图；
* 算法：float→单调 int32 映射 + 32 轮二分定位第 k 大阈值 + cumsum 收集。
"""

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _topk1_kernel(
    logits_ptr, len_ptr, out_idx_ptr,
    N, K,
    BLOCK_N: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_N)
    n = tl.load(len_ptr).to(tl.int32)
    n_eff = tl.minimum(n, N)
    mask = offs < n_eff
    x = tl.load(logits_ptr + offs, mask=mask, other=float("-inf"))

    # 直接在浮点上二分（比位变换简单，且 32 轮精度足够）
    fin = tl.where(mask, x, float("inf"))
    # 无效槽位置为 +inf 会污染 min；改用 -inf 参与 max、inf 参与 min
    x_min = tl.min(tl.where(mask, x, float("inf")), axis=0)
    x_max = tl.max(tl.where(mask, x, float("-inf")), axis=0)
    lo = x_min
    hi = x_max
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        cnt = tl.sum(tl.where(x >= mid, 1, 0).to(tl.int32), axis=0)
        ge = cnt >= K
        lo = tl.where(ge, mid, lo)
        hi = tl.where(ge, hi, mid)
    thr = lo

    gt = x > thr
    eq = (x == thr) & mask
    n_gt = tl.sum(tl.where(gt, 1, 0).to(tl.int32), axis=0)
    need = K - n_gt  # 还需要从 == thr 里取几个
    ord_eq = tl.cumsum(tl.where(eq, 1, 0).to(tl.int32), axis=0)
    take = gt | (eq & (ord_eq <= need))
    rank = tl.cumsum(tl.where(take, 1, 0).to(tl.int32), axis=0) - 1
    tl.store(out_idx_ptr + rank, offs.to(tl.int32), mask=take)
    tl.store(out_idx_ptr + offs, -1, mask=(offs >= n_eff) & (offs < K))


def qfnmx_topk_single_row(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    out_idx: torch.Tensor,
    k: int,
    scratch: Optional[dict] = None,
) -> torch.Tensor:
    """logits [1, N] fp32；lengths [1] int32；out_idx [1, K] int32 预分配（会被全量写入）。"""
    n = int(logits.shape[-1])
    block_n = triton.next_power_of_2(max(min(n, 4096), int(k)))
    _topk1_kernel[(1,)](
        logits, lengths, out_idx,
        n, int(k),
        BLOCK_N=block_n,
        num_warps=8, num_stages=1,
    )
    return out_idx
