"""J236：Q 侧 RMSNorm(无 weight) + RoPE(末 64 维) + 写 q_out，融合为 1 个 Triton kernel。

替代 `_rms_norm_weightless`(6 个 eager op) + `apply_rotary_emb_triton` + `copy_`，
在 decode T=1 时从 ~8 次 launch 降到 1 次。
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _q_kernel(q_ptr, o_ptr, freq_ptr, pos_ptr, eps,
              D: tl.constexpr, RP: tl.constexpr, HEADS: tl.constexpr,
              USE_EPS: tl.constexpr, OUT_FP8: tl.constexpr,
              BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    off = row.to(tl.int64)
    d = tl.arange(0, BLOCK_D)
    m = d < D
    x = tl.load(q_ptr + off * D + d, mask=m, other=0.0).to(tl.float32)
    if USE_EPS:
        var = tl.sum(x * x, axis=0) / D
        x = x * (1.0 / tl.sqrt(var + eps))
    p = tl.arange(0, RP)
    pos = tl.load(pos_ptr + off // HEADS)
    fr = tl.load(freq_ptr + pos.to(tl.int64) * (2 * RP) + p * 2)
    fi = tl.load(freq_ptr + pos.to(tl.int64) * (2 * RP) + p * 2 + 1)
    # 参考实现先把 normed 落回 bf16 再做 rope ⇒ 这里同样先舍入，保证逐位一致
    xb = x.to(tl.bfloat16).to(tl.float32)
    xr = tl.load(q_ptr + off * D + (D - 2 * RP) + p * 2)
    xi = tl.load(q_ptr + off * D + (D - 2 * RP) + p * 2 + 1)
    if USE_EPS:
        xr = (xr.to(tl.float32) * (1.0 / tl.sqrt(var + eps))).to(tl.bfloat16).to(tl.float32)
        xi = (xi.to(tl.float32) * (1.0 / tl.sqrt(var + eps))).to(tl.bfloat16).to(tl.float32)
    else:
        xr = xr.to(tl.float32)
        xi = xi.to(tl.float32)
    orr = xr * fr - xi * fi
    oi = xr * fi + xi * fr
    if OUT_FP8:
        q = tl.minimum(tl.maximum(xb, -448.0), 448.0).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        tl.store(o_ptr + off * D + d, q, mask=m)
    else:
        tl.store(o_ptr + off * D + d, xb.to(tl.bfloat16), mask=m)
    tl.store(o_ptr + off * D + (D - 2 * RP) + p * 2, orr.to(tl.bfloat16))
    tl.store(o_ptr + off * D + (D - 2 * RP) + p * 2 + 1, oi.to(tl.bfloat16))


def q_norm_rope_fused(q: torch.Tensor, q_out: torch.Tensor, eps, freqs_cis: torch.Tensor,
                      positions: torch.Tensor, heads: int) -> None:
    D = q.shape[-1]
    rows = q.numel() // D
    freq_real = torch.view_as_real(freqs_cis).flatten(-2)
    RP = freq_real.shape[-1] // 2
    _q_kernel[(rows,)](q, q_out, freq_real, positions, float(eps or 0.0),
                       D=D, RP=RP, HEADS=heads, USE_EPS=(eps is not None),
                       OUT_FP8=(q_out.dtype == torch.float8_e4m3fn),
                       BLOCK_D=triton.next_power_of_2(D), num_warps=1)
