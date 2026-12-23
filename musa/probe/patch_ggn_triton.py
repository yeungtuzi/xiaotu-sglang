"""grouped_gemma_rmsnorm：MUSA 用单 Triton kernel 替代 12 算子 eager 兜底。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/kernels/ops/layernorm/grouped_gemma_rmsnorm.py"
s = open(P).read()
if "QFNMX_GGN_TRITON" in s:
    print("already")
    raise SystemExit(0)

kernel = '''

# ================= QFNMX_GGN_TRITON =================
import os as _os_ggn

import triton as _tl
import triton.language as _tll


@_tl.jit
def _qfnmx_ggn_kernel(X, W, OUT, hidden, group_size, eps, BLOCK: _tll.constexpr):
    row = _tll.program_id(0)
    g = _tll.program_id(1)
    offs = _tll.arange(0, BLOCK)
    mask = offs < group_size
    base = row * hidden + g * group_size
    x = _tll.load(X + base + offs, mask=mask, other=0.0).to(_tll.float32)
    var = _tll.sum(x * x, axis=0) / group_size
    inv = _tll.rsqrt(var + eps)
    w = _tll.load(W + g * group_size + offs, mask=mask, other=0.0).to(_tll.float32)
    y = x * inv * (1.0 + w)
    _tll.store(OUT + base + offs, y.to(OUT.dtype.element_ty), mask=mask)


def _qfnmx_ggn_triton(x, weight, out, hidden_size, group_size, eps):
    xc = x if x.is_contiguous() else x.contiguous()
    n_rows = xc.shape[0]
    n_groups = hidden_size // group_size
    block = _tl.next_power_of_2(int(group_size))
    _qfnmx_ggn_kernel[(n_rows, n_groups)](
        xc, weight, out, hidden_size, group_size, float(eps), BLOCK=block
    )
    return out
# =============== end QFNMX_GGN_TRITON ===============
'''
s = s + kernel

old = """    if _is_musa():
        n_groups = hidden_size // group_size
        xg = x.view(-1, n_groups, group_size)
        inv = torch.rsqrt(xg.pow(2).mean(dim=-1, keepdim=True) + eps)
        w = (1.0 + weight.view(n_groups, group_size)).to(x.dtype)
        out.copy_((xg * inv * w).view(-1, hidden_size))
        return out.reshape(input.shape)"""
new = """    if _is_musa():
        if _os_ggn.environ.get("QFNMX_GGN_TRITON", "1") == "1":
            # QFNMX_GGN_TRITON: 单 kernel 融合（替代 12 个 eager 算子）
            _qfnmx_ggn_triton(x, weight, out, hidden_size, group_size, eps)
            return out.reshape(input.shape)
        n_groups = hidden_size // group_size
        xg = x.view(-1, n_groups, group_size)
        inv = torch.rsqrt(xg.pow(2).mean(dim=-1, keepdim=True) + eps)
        w = (1.0 + weight.view(n_groups, group_size)).to(x.dtype)
        out.copy_((xg * inv * w).view(-1, hidden_size))
        return out.reshape(input.shape)"""
assert old in s, "musa branch anchor"
s = s.replace(old, new, 1)
open(P, "w").write(s)
ast.parse(s)
print("ggn triton installed")
