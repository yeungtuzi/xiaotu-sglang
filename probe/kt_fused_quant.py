"""kt_fused_quant.py —— 融合 silu+mul+量化 kernel 的「总行数依赖」判据（离线，不重启服务）。

被测：sglang_per_token_group_quant_8bit(fuse_silu_and_mul=True)
生产调用点：fused_moe.py:704，x=[total_slots, N]，group_size=block_shape[1]=128，
           生产 N=640 ⇒ groups=5（奇数）
判据（因果性）：同一个前 51 行，在不同总行数下必须逐位相同。
用法（容器内）：python3 kt_fused_quant.py
"""
import sys

import torch

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
from sglang.srt.layers.quantization.fp8_kernel import (  # noqa: E402
    sglang_per_token_group_quant_8bit,
)

DEV = "musa"
GS = 128


def run(x):
    return sglang_per_token_group_quant_8bit(
        x=x,
        dst_dtype=torch.float8_e4m3fn,
        group_size=GS,
        fuse_silu_and_mul=True,
        enable_v2=True,
    )


def ref(x, gs=GS):
    """torch 参考：silu(gate)*up -> 按 gs 分组做 fp8 e4m3 对称量化。"""
    n2 = x.shape[-1] // 2
    gate = x[:, :n2].float()
    up = x[:, n2:].float()
    y = torch.nn.functional.silu(gate) * up
    m = y.shape[-1]
    mpad = (m + gs - 1) // gs * gs
    if mpad != m:
        y = torch.nn.functional.pad(y, (0, mpad - m))
    y = y.view(-1, mpad // gs, gs)
    amax = y.abs().amax(dim=-1, keepdim=True).clamp(min=1e-10)
    scale = amax / 448.0
    q = (y / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    return q.view(y.shape[0], -1)[:, :m], scale.squeeze(-1)


torch.manual_seed(0)
print("== 1) 总行数依赖（因果性）：同前 51 行，不同总行数 ==")
print("%8s %6s %14s %14s" % ("M", "groups", "q_maxdiff", "scale_maxdiff"))
for width in (640, 1280):
    base = torch.randn(51, width, device=DEV, dtype=torch.bfloat16) * 0.5
    groups = (width // 2) // GS
    q0, s0 = run(base)
    for total in (51, 64, 128, 204, 300, 512, 1024, 2048):
        x = torch.randn(total, width, device=DEV, dtype=torch.bfloat16) * 0.5
        x[:51] = base
        q, s = run(x)
        dq = float((q[:51].float() - q0.float()).abs().max())
        ds = float((s[:51] - s0).abs().max())
        mark = "✅" if dq == 0.0 and ds == 0.0 else "❌"
        print("%8d %6d %14.4e %14.4e %s" % (total, groups, dq, ds, mark))

print()
print("== 2) 与 torch 参考对拍（M=51, 单次）==")
for width in (640, 1280):
    x = torch.randn(51, width, device=DEV, dtype=torch.bfloat16) * 0.5
    q, s = run(x)
    rq, rs = ref(x)
    n = rq.shape[1]
    dq = float((q[:, :n].float() - rq.float()).abs().max())
    ds = float((s[:, : rq.shape[1] // GS if False else rs.shape[-1]].float() - rs.float()).abs().max()) if False else float((s.float() - rs.float()).abs().max())
    mag = float(rq.float().abs().max())
    print("width=%d groups=%d  q_diff=%.4e (|q|max=%.3e)  scale_diff=%.4e  oracle_nan=%s kernel_nan=%s"
          % (width, (width // 2) // GS, dq, mag, ds,
             bool(torch.isnan(rq.float()).any()), bool(torch.isnan(q.float()).any())))
