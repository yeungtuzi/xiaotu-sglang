"""QFNMX 融合路由：softmax + top-k 单 kernel（替代 topk_softmax/radix/gather/sort）。"""
import torch
import triton
import triton.language as tl


@triton.jit
def _router_topk(LOG, IDS, WTS, E: tl.constexpr, K: tl.constexpr, RENORM: tl.constexpr):
    t = tl.program_id(0)
    cols = tl.arange(0, E)
    lg = tl.load(LOG + t * E + cols).to(tl.float32)
    m = tl.max(lg, 0)
    e = tl.exp2((lg - m) * 1.4426950408889634)
    p = e / tl.sum(e, 0)
    for j in range(K):
        idx = tl.argmax(p, 0)
        v = tl.max(p, 0)
        tl.store(IDS + t * K + j, idx.to(tl.int32))
        tl.store(WTS + t * K + j, v)
        p = tl.where(cols == idx, -1.0, p)
    if RENORM:
        jj = tl.arange(0, 16)
        msk = jj < K
        w = tl.load(WTS + t * K + jj, mask=msk, other=0.0)
        tl.store(WTS + t * K + jj, w / tl.sum(w, 0), mask=msk)


def qfnmx_topk(hidden_states, gating_output, topk, renormalize):
    M, E = gating_output.shape
    dev = gating_output.device
    logits = gating_output if gating_output.dtype == torch.float32 else gating_output.float()
    if not logits.is_contiguous():
        logits = logits.contiguous()
    ids = torch.empty(M, topk, dtype=torch.int32, device=dev)
    wts = torch.empty(M, topk, dtype=torch.float32, device=dev)
    _router_topk[(M,)](logits, ids, wts, triton.next_power_of_2(E), topk, bool(renormalize))
    return wts, ids
