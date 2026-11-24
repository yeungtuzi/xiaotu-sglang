"""fp4(E2M1)→bf16 的 Triton 反量化内核（**纯整数位运算**，绕开 Triton-MUSA 的 TruncFOp 缺陷）。

E2M1 编码（4 bit）：[sign(1) | exp(2) | mant(1)]，值 = sign * (e==0 ? m*0.5 : (1+m/2)*2^(e-1))。
bf16 的指数=8bit、尾数=7bit，所以：
  - 规格化：bf16_exp = e-1+s、bf16_mant = m<<6
  - 次正规：bf16_exp = s-1、bf16_mant = 0，且 m==0 时整体为 0
其中 s 是 ue8m0 scale 字节（scale = 2^(s-127)）。
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _dequant_kernel(
    packed_ptr,
    scale_ptr,
    out_ptr,
    n_rows,
    cols: tl.constexpr,
    group: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    total = n_rows * cols
    mask = idx < total

    row = idx // cols
    col = idx % cols
    byte = tl.load(packed_ptr + row * (cols // 2) + (col // 2), mask=mask, other=0)
    shift = (col & 1) * 4
    nib = (byte >> shift) & 0xF
    s = tl.load(scale_ptr + row * (cols // group) + (col // group), mask=mask, other=127)

    sign = (nib >> 3) & 1
    e = (nib >> 1) & 3
    m = nib & 1

    normal_exp = tl.maximum(tl.minimum(e - 1 + s, 254), 1)
    sub_exp = tl.maximum(tl.minimum(s - 1, 254), 1)
    bits_normal = (sign << 15) | (normal_exp << 7) | (m << 6)
    bits_sub = (sign << 15) | (sub_exp << 7)
    bits_zero = sign << 15
    bits_sub = tl.where(m == 0, bits_zero, bits_sub)
    bits = tl.where(e == 0, bits_sub, bits_normal)
    tl.store(out_ptr + idx, bits.to(tl.uint16), mask=mask)


def dequant_fp4_bf16(
    packed: torch.Tensor, scale_u8: torch.Tensor, out: torch.Tensor = None
) -> torch.Tensor:
    """packed [rows, cols/2] uint8 + scale [rows, cols/32] uint8 → bf16 [rows, cols]。"""
    rows, half = packed.shape
    cols = half * 2
    if out is None:
        out = torch.empty((rows, cols), dtype=torch.bfloat16, device=packed.device)
    out_u16 = out.view(torch.uint16)
    BLOCK = 1024
    total = rows * cols
    grid = (triton.cdiv(total, BLOCK),)
    _dequant_kernel[grid](
        packed, scale_u8, out_u16, rows, cols, 32, BLOCK=BLOCK, num_warps=4
    )
    return out
