"""kt_router.py —— 路由「总行数依赖」判据（离线，不重启服务）。

背景 J2：layer0 gate logits 逐位相同（GATE_CAUSAL logits_maxdiff=0），
但 topk_ids 完全不同（510/510 槽）⇒ 病灶在 logits→(ids,weights)。

本脚本逐个分支测 `fused_topk`（生产入口）：同一段前 51 行 logits、改变总行数，
前 51 行的 (ids, weights) 必须逐位相同，且应与 torch 参考一致。
"""
import sys

import torch

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
from sglang.srt.layers.moe.topk import fused_topk  # noqa: E402

DEV = "musa"
E, K = 512, 10
torch.manual_seed(0)
base = torch.randn(51, E, device=DEV, dtype=torch.float32) * 3.0
h51 = torch.randn(51, 2560, device=DEV, dtype=torch.bfloat16)


def call(lg, scoring, renorm=False, bias=None, nshared=0):
    h = torch.randn(lg.shape[0], 2560, device=DEV, dtype=torch.bfloat16)
    return fused_topk(h, lg, K, renormalize=renorm, correction_bias=bias,
                      scoring_func=scoring, num_fused_shared_experts=nshared)


def torch_softmax_ref(lg, renorm):
    p = torch.softmax(lg.float(), dim=-1)
    v, i = torch.topk(p, K, dim=-1)
    if renorm:
        v = v / v.sum(-1, keepdim=True)
    return i, v


def sets_equal_rows(a, b):
    return sum(1 for x, y in zip(a.tolist(), b.tolist()) if set(x) == set(y))


def case(name, scoring, renorm=False, bias=None, nshared=0):
    try:
        w51, i51 = call(base, scoring, renorm, bias, nshared)
    except Exception as e:
        print("%-40s SKIP: %s" % (name, str(e).splitlines()[0][:110]))
        return
    res = []
    for M in (60, 204, 512):
        lg = torch.randn(M, E, device=DEV, dtype=torch.float32) * 3.0
        lg[:51] = base
        w, i = call(lg, scoring, renorm, bias, nshared)
        n = min(51, i.shape[0])
        res.append((M, int((i51 != i[:n]).sum()), float((w51 - w[:n]).abs().max()), i[:n], w[:n]))
    # torch 参考（用 M=60 的前 51 行 logits）
    lg60 = torch.randn(60, E, device=DEV, dtype=torch.float32) * 3.0
    lg60[:51] = base
    if scoring == "softmax":
        ri, rw = torch_softmax_ref(lg60[:51], renorm)
        ref_bad = 51 - sets_equal_rows(res[0][3].cpu(), ri.cpu())
        ref_str = "torch参考不一致行=%2d/51" % ref_bad
    else:
        ref_str = "torch参考=略"
    ok = all(r[1] == 0 and r[2] == 0.0 for r in res) and ("不一致行= 0" in ref_str)
    print("%-40s %s  %s %s" % (
        name, "  ".join("M=%d ids差=%3d w差=%.1e" % (r[0], r[1], r[2]) for r in res),
        ref_str, "✅" if ok else "❌"))


print("E=%d K=%d" % (E, K))
case("softmax renorm=F", "softmax", False)
case("softmax renorm=T", "softmax", True)
case("softmax bias=0", "softmax", False, torch.zeros(E, device=DEV))
case("sigmoid renorm=F", "sigmoid", False)
case("sigmoid bias=0", "sigmoid", False, torch.zeros(E, device=DEV))
