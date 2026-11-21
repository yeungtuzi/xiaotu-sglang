"""apply_rotary_emb：MUSA 上用单 Triton kernel 替代 chunk+4mul+add+cat。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/rotary_embedding/utils.py"
s = open(P).read()
if "QFNMX_ROTARY_TRITON" in s:
    print("already")
    raise SystemExit(0)

kernel = '''

# ================= QFNMX_ROTARY_TRITON =================
import os as _os_rot

import triton as _tlr
import triton.language as _tlr_l


@_tlr.jit
def _qfnmx_rotary_kernel(
    X, COS, SIN, OUT, num_heads, HALF: _tlr_l.constexpr, D: _tlr_l.constexpr
):
    row = _tlr_l.program_id(0)
    t = row // num_heads
    offs = _tlr_l.arange(0, HALF)
    x1 = _tlr_l.load(X + row * D + offs).to(_tlr_l.float32)
    x2 = _tlr_l.load(X + row * D + HALF + offs).to(_tlr_l.float32)
    c = _tlr_l.load(COS + t * HALF + offs).to(_tlr_l.float32)
    s = _tlr_l.load(SIN + t * HALF + offs).to(_tlr_l.float32)
    o1 = x1 * c - x2 * s
    o2 = x2 * c + x1 * s
    _tlr_l.store(OUT + row * D + offs, o1.to(OUT.dtype.element_ty))
    _tlr_l.store(OUT + row * D + HALF + offs, o2.to(OUT.dtype.element_ty))


def _qfnmx_rotary_triton(x, cos, sin):
    T, H, D = x.shape
    half = D // 2
    out = torch.empty_like(x)
    _qfnmx_rotary_kernel[(T * H,)](
        x, cos, sin, out, H, HALF=half, D=D
    )
    return out
# =============== end QFNMX_ROTARY_TRITON ===============
'''
s = s + kernel

old = """    cos = cos.unsqueeze(-2).to(x.dtype)
    sin = sin.unsqueeze(-2).to(x.dtype)
    if is_neox_style:"""
new = """    if (
        is_neox_style
        and _os_rot.environ.get("QFNMX_ROTARY_TRITON", "1") == "1"
        and x.dim() == 3
        and x.is_contiguous()
        and cos.dim() == 2
        and (x.shape[-1] // 2) > 0
        and (x.shape[-1] // 2) & ((x.shape[-1] // 2) - 1) == 0
        and x.shape[-1] <= 1024
    ):
        # QFNMX_ROTARY_TRITON: 单 kernel 融合
        return _qfnmx_rotary_triton(x, cos, sin)
    cos = cos.unsqueeze(-2).to(x.dtype)
    sin = sin.unsqueeze(-2).to(x.dtype)
    if is_neox_style:"""
assert old in s, "rotary anchor"
s = s.replace(old, new, 1)
open(P, "w").write(s)
ast.parse(s)
print("rotary triton installed")
