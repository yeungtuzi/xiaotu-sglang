"""hyperconnection 融合（v2，按当前代码锚点）。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/hyperconnection.py"
s = open(P).read()
if "QFNMX_HC_TRITON" in s:
    print("already")
    raise SystemExit(0)

kern = '''

# ================= QFNMX_HC_TRITON =================
import os as _os_hct

import triton as _tlh
import triton.language as _tlh_l


@_tlh.jit
def _qfnmx_hc_mix_tail(M, H, OUT, hs, hc: _tlh_l.constexpr, BLOCK: _tlh_l.constexpr):
    row = _tlh_l.program_id(0)
    blk = _tlh_l.program_id(1)
    offs = blk * BLOCK + _tlh_l.arange(0, BLOCK)
    mask = offs < hs
    acc = _tlh_l.zeros((BLOCK,), _tlh_l.float32)
    for g in _tlh_l.static_range(hc):
        idx = row * (hc * hs) + g * hs + offs
        m = _tlh_l.load(M + idx, mask=mask, other=0.0).to(_tlh_l.float32)
        h = _tlh_l.load(H + idx, mask=mask, other=0.0).to(_tlh_l.float32)
        acc += _tlh_l.sigmoid(m) * h
    _tlh_l.store(OUT + row * hs + offs, (acc / hc).to(OUT.dtype.element_ty), mask=mask)


@_tlh.jit
def _qfnmx_hc_combine(RES, BO, BW, OUT, hs, hc: _tlh_l.constexpr, BLOCK: _tlh_l.constexpr):
    row = _tlh_l.program_id(0)
    blk = _tlh_l.program_id(1)
    offs = blk * BLOCK + _tlh_l.arange(0, BLOCK)
    mask = offs < hs
    bo = _tlh_l.load(BO + row * hs + offs, mask=mask, other=0.0).to(_tlh_l.float32)
    for g in _tlh_l.static_range(hc):
        idx = row * (hc * hs) + g * hs + offs
        r = _tlh_l.load(RES + idx, mask=mask, other=0.0).to(_tlh_l.float32)
        w = _tlh_l.load(BW + row * hc + g).to(_tlh_l.float32)
        _tlh_l.store(OUT + idx, (r + bo * w).to(OUT.dtype.element_ty), mask=mask)


def _qfnmx_hc_mix_tail(m, h, hc, hs):
    rows = m.shape[0]
    out = torch.empty((rows, hs), dtype=h.dtype, device=h.device)
    _qfnmx_hc_mix_tail[(rows, (hs + 1023) // 1024)](m, h, out, hs, hc, BLOCK=1024)
    return out


def _qfnmx_hc_combine(residual, bo, bw, hc, hs):
    rows = residual.shape[0]
    out = torch.empty_like(residual)
    _qfnmx_hc_combine[(rows, (hs + 1023) // 1024)](
        residual, bo, bw, out, hs, hc, BLOCK=1024
    )
    return out
# =============== end QFNMX_HC_TRITON ===============
'''
s = s + kern

# --- mix tail ---
old_mix = """            output = (
                input_mix_weight * hyper_input_normed.unflatten(-1, (hc, hs))
            ).mean(dim=-2)"""
new_mix = """            if _os_hct.environ.get("QFNMX_HC_TRITON", "1") == "1":
                _rows = input_mix_weight.shape[0]
                output = _qfnmx_hc_mix_tail(
                    input_mix_weight.reshape(_rows, -1),
                    hyper_input_normed.reshape(_rows, -1),
                    hc,
                    hs,
                )
            else:
                output = (
                    input_mix_weight * hyper_input_normed.unflatten(-1, (hc, hs))
                ).mean(dim=-2)"""
assert old_mix in s, "mix anchor"
s = s.replace(old_mix, new_mix, 1)

# --- combine ---
old_comb = """            R = residual.unflatten(-1, (hc, hs))
            block_inject_weight_out = 2 * torch.sigmoid(
                F.linear(normed_residual, block_inject_weight) / hc
            )
            injection = block_output.unsqueeze(-2) * block_inject_weight_out.unsqueeze(
                -1
            )
            return (R + injection).flatten(-2)"""
new_comb = """            block_inject_weight_out = 2 * torch.sigmoid(
                F.linear(normed_residual, block_inject_weight) / hc
            )
            if _os_hct.environ.get("QFNMX_HC_TRITON", "1") == "1":
                return _qfnmx_hc_combine(
                    residual, block_output, block_inject_weight_out, hc, hs
                )
            R = residual.unflatten(-1, (hc, hs))
            injection = block_output.unsqueeze(-2) * block_inject_weight_out.unsqueeze(
                -1
            )
            return (R + injection).flatten(-2)"""
assert old_comb in s, "combine anchor"
s = s.replace(old_comb, new_comb, 1)
open(P, "w").write(s)
ast.parse(s)
print("hc triton v2 installed")
