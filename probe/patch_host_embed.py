"""PLE/embedding：从 pinned 主机内存 gather（UVA），支持 fp8 表 + per-row scale。"""
import ast

MOD = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/quantization/host_gather.py"
P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/quantization/unquant.py"

CODE = '''"""QFNMX_HOST_GATHER: 从 pinned 主机内存直接 gather（MUSA UVA，实测 41 GB/s）。"""

import torch
import triton
import triton.language as tl


@triton.jit
def _e4m3_to_f32(b):
    """e4m3 字节 -> f32（纯整数位运算，避开 Triton float8 dtype 差异）。"""
    i = b.to(tl.int32)
    ex = (i >> 3) & 0xF
    m = i & 0x7
    bits = ((ex + 120) << 23) | (m << 20)
    v = tl.where(ex == 0, m.to(tl.float32) * 1.953125e-03, bits.to(tl.float32, bitcast=True))
    return tl.where(((i >> 7) & 1) == 1, -v, v)


@triton.jit
def _host_gather_kernel(
    W, IDX, SC, OUT, D, NROW,
    BLOCK: tl.constexpr,
    FP8: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    SCALAR_SCALE: tl.constexpr,
):
    row = tl.program_id(0)
    if row < NROW:
        idx = tl.load(IDX + row).to(tl.int64)
        offs = tl.arange(0, BLOCK)
        mask = offs < D
        if FP8:
            b = tl.load(W + idx * D + offs, mask=mask, other=0)
            v = _e4m3_to_f32(b)
        else:
            v = tl.load(W + idx * D + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_SCALE:
            if SCALAR_SCALE:
                s = tl.load(SC).to(tl.float32)
            else:
                s = tl.load(SC + row).to(tl.float32)
            v = v * s
        tl.store(OUT + row * D + offs, v.to(OUT.dtype.element_ty), mask=mask)


def host_embedding_gather(weight, indices, scale=None):
    """weight 可以是 pinned host（UVA 直接读）或设备张量。"""
    fp8 = weight.dtype in (
        getattr(torch, "float8_e4m3fn", None),
        getattr(torch, "float8_e5m2", None),
    )
    w = weight.view(torch.uint8) if fp8 else weight
    w = w.contiguous()
    idx = indices.reshape(-1).contiguous()
    nrow = idx.numel()
    d = weight.shape[1]
    out = torch.empty((nrow, d), dtype=torch.bfloat16, device=idx.device)
    has_scale = scale is not None
    scalar_scale = has_scale and scale.numel() == 1
    sc = scale.reshape(-1) if has_scale else out
    block = triton.next_power_of_2(min(max(int(d), 16), 1024))
    _host_gather_kernel[(nrow,)](
        w, idx, sc, out, d, nrow,
        BLOCK=block, FP8=fp8, HAS_SCALE=has_scale, SCALAR_SCALE=scalar_scale,
    )
    return out
'''

open(MOD, "w").write(CODE)
ast.parse(open(MOD).read())

s = open(P).read()
if "QFNMX_HOST_EMBED" in s:
    print("unquant already patched")
else:
    old = """            _w = layer.weight
            _fp8 = (getattr(torch, "float8_e4m3fn", None), getattr(torch, "float8_e5m2", None))"""
    new = """            _w = layer.weight
            # QFNMX_HOST_EMBED: 表在 pinned 主机内存时走 UVA gather（index_select 在 MUSA 不可用）
            if _w.device.type == "cpu":
                from sglang.srt.layers.quantization.host_gather import (
                    host_embedding_gather,
                )

                return host_embedding_gather(
                    _w, input_, getattr(layer, "weight_scale", None)
                )
            _fp8 = (getattr(torch, "float8_e4m3fn", None), getattr(torch, "float8_e5m2", None))"""
    assert old in s, "embed anchor"
    s = s.replace(old, new, 1)
    open(P, "w").write(s)
    ast.parse(open(P).read())
print("host_embed installed")
