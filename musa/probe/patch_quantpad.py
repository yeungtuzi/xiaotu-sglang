"""Python 侧规避：奇数 group 时把宽度 pad 一个 group，算完裁掉。
（MUSA 量化 kernel 在奇数 group 下会写出 nan，见 dev-docs §73/§74）"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/kernels/ops/quantization/fp8_kernel.py"
s = open(p).read()
if "QFNMX_QUANT_PAD" in s:
    print("already"); raise SystemExit(0)
old = """    return sglang_per_token_group_quant_fp8(
        x=x,
        group_size=group_size,
        eps=eps,
        column_major_scales=column_major_scales,
        scale_tma_aligned=scale_tma_aligned,
        scale_ue8m0=scale_ue8m0,
        fuse_silu_and_mul=fuse_silu_and_mul,
        masked_m=masked_m,
        enable_v2=enable_v2,
    )"""
assert s.count(old) == 1, s.count(old)
new = """    # QFNMX_QUANT_PAD: MUSA 量化 kernel 在"奇数个 group"时会写出 nan/错位
    # （group_size=128、宽 640 => 5 组，正是生产 MoE 激活量化的形状）。
    # 规避：宽度补一个 group 变成偶数，算完再裁掉。
    _qfnmx_groups = x.shape[-1] // group_size
    if (
        masked_m is None
        and (_qfnmx_groups % 2 == 1)
        and bool(getattr(x, "is_musa", False))
    ):
        import torch.nn.functional as _F

        _qfnmx_pad = group_size
        _qfnmx_x = _F.pad(x, (0, _qfnmx_pad))
        _qfnmx_q, _qfnmx_s = sglang_per_token_group_quant_fp8(
            x=_qfnmx_x,
            group_size=group_size,
            eps=eps,
            column_major_scales=column_major_scales,
            scale_tma_aligned=scale_tma_aligned,
            scale_ue8m0=scale_ue8m0,
            fuse_silu_and_mul=fuse_silu_and_mul,
            masked_m=masked_m,
            enable_v2=enable_v2,
        )
        _qfnmx_out_cols = x.shape[-1] // (2 if fuse_silu_and_mul else 1)
        return (
            _qfnmx_q[..., :_qfnmx_out_cols].contiguous(),
            _qfnmx_s[..., :_qfnmx_groups].contiguous(),
        )

    return sglang_per_token_group_quant_fp8(
        x=x,
        group_size=group_size,
        eps=eps,
        column_major_scales=column_major_scales,
        scale_tma_aligned=scale_tma_aligned,
        scale_ue8m0=scale_ue8m0,
        fuse_silu_and_mul=fuse_silu_and_mul,
        masked_m=masked_m,
        enable_v2=enable_v2,
    )"""
s = s.replace(old, new, 1)
ast.parse(s)
open(p + ".qpad_bak", "w").write(open(p).read())
open(p, "w").write(s)
print("quant pad workaround installed")
