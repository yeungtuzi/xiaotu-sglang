"""Fused MXFP4 -> bf16 dequantization straight into K-major layout (Triton)."""
import torch
import triton
import triton.language as tl


@triton.jit
def _deq_kmajor_kernel(
    p_ptr, s_ptr, o_ptr,
    R, C,
    BR: tl.constexpr, BC: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    rows = pid_r * BR + tl.arange(0, BR)
    cols = pid_c * BC + tl.arange(0, BC)
    rmask = rows < R
    cmask = cols < C
    b = tl.load(
        p_ptr + rows[:, None] * (C // 2) + (cols[None, :] // 2),
        mask=rmask[:, None], other=0,
    )
    nib = tl.where((cols[None, :] & 1) == 0, b & 0x0F, (b >> 4) & 0x0F).to(tl.int32)
    e = (nib >> 1) & 3
    m = nib & 1
    mag = tl.where(e == 0, m.to(tl.float32) * 0.5,
                   (1.0 + m.to(tl.float32) * 0.5) * tl.exp2((e - 1).to(tl.float32)))
    val = tl.where((nib & 8) != 0, -mag, mag)
    sc = tl.load(
        s_ptr + rows[:, None] * (C // 32) + (cols[None, :] // 32),
        mask=rmask[:, None], other=127,
    )
    val = (val * tl.exp2(sc.to(tl.float32) - 127.0)).to(tl.bfloat16)
    vt = tl.trans(val)
    tl.store(
        o_ptr + cols[:, None] * R + rows[None, :],
        vt, mask=cmask[:, None] & rmask[None, :],
    )


def dequant_fp4_kmajor(packed: torch.Tensor, scale: torch.Tensor, out: torch.Tensor = None,
                       BR: int = 64, BC: int = 128):
    """packed [R, C/2] uint8, scale [R, C/32] uint8 -> out [C, R] bf16."""
    R, half = packed.shape
    C = half * 2
    if out is None:
        out = torch.empty((C, R), dtype=torch.bfloat16, device=packed.device)
    grid = (triton.cdiv(R, BR), triton.cdiv(C, BC))
    _deq_kmajor_kernel[grid](packed, scale, out, R, C, BR=BR, BC=BC, num_warps=8)
    return out
