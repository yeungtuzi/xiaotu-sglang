"""把已验证的 MUSA 融合 kernel 接入 hyperconnection：
  1) GroupedGemmaRMSNorm.forward -> grouped_rmsnorm_musa（1 kernel 替 6）
  2) GatedResidual.combine（partials is None 分支）-> hc_combine_inject_musa
全部用 QFNMX_HC_FUSED=1 门禁，异常自动回退原实现。"""
import os
import shutil

ROOT = "/home/mccuseradmin/s5000/sglang-qsa/python/sglang"
MOD = os.path.join(ROOT, "kernels/ops/layernorm/hc_fused_musa.py")
HC = os.path.join(ROOT, "srt/layers/hyperconnection.py")

MODULE = '''"""MUSA 融合 kernel：grouped RMSNorm 与 hyperconnection combine。

由 probe/patch_hc_fused.py 生成；仅在 QFNMX_HC_FUSED=1 时被调用。
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _grouped_rmsnorm_kernel(x_ptr, w_ptr, out_ptr, H: tl.constexpr, EPS: tl.constexpr,
                            BLOCK: tl.constexpr):
    g = tl.program_id(0)
    row = tl.program_id(1)
    G: tl.constexpr = tl.num_programs(0)
    base = row.to(tl.int64) * (G * H) + g * H
    ss = tl.zeros([BLOCK], tl.float32)
    for k0 in range(0, H, BLOCK):
        offs = k0 + tl.arange(0, BLOCK)
        mask = offs < H
        x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        ss += x * x
    var = tl.sum(ss, axis=0) / H
    rstd = 1.0 / tl.sqrt(var + EPS)
    for k0 in range(0, H, BLOCK):
        offs = k0 + tl.arange(0, BLOCK)
        mask = offs < H
        x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + g * H + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + base + offs, (x * rstd * (1.0 + w)).to(tl.bfloat16), mask=mask)


@triton.jit
def _combine_inject_kernel(block_ptr, resid_ptr, w_ptr, norm_ptr, out_ptr,
                           H: tl.constexpr, HC: tl.constexpr,
                           BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    c = tl.program_id(0)
    blk = tl.program_id(1)
    row = tl.program_id(2)
    offs_j = blk * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_j = offs_j < H
    g0 = 0.0
    norm_base = norm_ptr + row.to(tl.int64) * H
    w_base = w_ptr + c.to(tl.int64) * H
    for k0 in range(0, H, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < H
        x = tl.load(norm_base + offs_k, mask=mask_k, other=0.0).to(tl.float32)
        w = tl.load(w_base + offs_k, mask=mask_k, other=0.0).to(tl.float32)
        g0 += tl.sum(w * x, axis=0)
    gate = 2.0 * tl.sigmoid(g0 / HC)
    base = row.to(tl.int64) * (HC * H) + c.to(tl.int64) * H
    res = tl.load(resid_ptr + base + offs_j, mask=mask_j, other=0.0).to(tl.float32)
    blk_v = tl.load(block_ptr + row.to(tl.int64) * H + offs_j, mask=mask_j, other=0.0).to(tl.float32)
    tl.store(out_ptr + base + offs_j, (res + blk_v * gate).to(tl.bfloat16), mask=mask_j)


def grouped_rmsnorm_musa(x, w, groups: int, eps: float):
    G = groups
    H = x.shape[-1] // G
    out = torch.empty_like(x)
    _grouped_rmsnorm_kernel[(G, x.shape[0])](x, w, out, H=H, EPS=eps, BLOCK=1024)
    return out


def hc_combine_inject_musa(block_output, residual, inject_weight, normed_residual, hc: int):
    T, HC_H = residual.shape
    H = HC_H // hc
    out = torch.empty_like(residual)
    BLOCK_N = 1024
    _combine_inject_kernel[(hc, triton.cdiv(H, BLOCK_N), T)](
        block_output, residual, inject_weight, normed_residual, out,
        H=H, HC=hc, BLOCK_N=BLOCK_N, BLOCK_K=512,
    )
    return out
'''

open(MOD, "w").write(MODULE)

src = open(HC).read()
if "hc_fused_musa" in src:
    print("already patched")
    raise SystemExit(0)

shutil.copyfile(HC, HC + ".bak_hcfused")

# 1) norm
anchor = """    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            self._jit_group_size is not None"""
norm_patch = """    def forward(self, x: torch.Tensor) -> torch.Tensor:
        import os as _os
        if (
            _os.environ.get("QFNMX_HC_FUSED") == "1"
            and self.group_size is not None
            and x.dim() == 2
            and x.shape[-1] % self.group_size == 0
            and x.dtype == torch.bfloat16
        ):
            try:
                from sglang.kernels.ops.layernorm.hc_fused_musa import (
                    grouped_rmsnorm_musa,
                )
                return grouped_rmsnorm_musa(
                    x, self.weight, x.shape[-1] // self.group_size,
                    self.variance_epsilon,
                )
            except Exception as _e:
                print(f"[QFNMX] fused norm fallback: {_e}", flush=True)
        if (
            self._jit_group_size is not None"""
if anchor not in src:
    print("ANCHOR1 MISS")
    raise SystemExit(1)
src = src.replace(anchor, norm_patch, 1)

# 2) combine
anchor2 = """        norm_g = partials = None
        if state is not None:
            if state.ndim == 2:
                norm_g = state
            else:
                partials = state"""
comb_patch = anchor2 + """
        import os as _os
        if (
            _os.environ.get("QFNMX_HC_FUSED") == "1"
            and partials is None
            and hyper_input_normed is not None
            and block_output.dtype == torch.bfloat16
            and hyper_input.dtype == torch.bfloat16
        ):
            try:
                from sglang.kernels.ops.layernorm.hc_fused_musa import (
                    hc_combine_inject_musa,
                )
                return hc_combine_inject_musa(
                    block_output, hyper_input,
                    self.block_inject_weight.weight, hyper_input_normed,
                    self.hc_count,
                )
            except Exception as _e:
                print(f"[QFNMX] fused combine fallback: {_e}", flush=True)"""
if anchor2 not in src:
    print("ANCHOR2 MISS")
    raise SystemExit(1)
src = src.replace(anchor2, comb_patch, 1)
open(HC, "w").write(src)
print("patched hyperconnection.py + wrote module")
