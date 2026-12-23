"""把 mxfp4（e2m1 packed + e8m0 g32）LUT 解码加进 MUSA 的 Triton MoE kernel（纯新增分支）。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py"
s = open(p).read()
if "_MXFP4_W4A16" in s:
    print("already")
    raise SystemExit(0)

# 1) 模块级：开关 + LUT
helper = '''_MXFP4_W4A16 = False


def set_mxfp4_w4a16(enabled: bool) -> None:
    global _MXFP4_W4A16
    _MXFP4_W4A16 = bool(enabled)


_MXFP4_LUT_CACHE = {}


def _mxfp4_lut(device):
    """e2m1 的 16 个取值表（含符号位：bit3 为符号）。"""
    key = str(device)
    t = _MXFP4_LUT_CACHE.get(key)
    if t is None:
        import torch as _t

        vals = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ]
        t = _t.tensor(vals, dtype=_t.float32, device=device)
        _MXFP4_LUT_CACHE[key] = t
    return t


'''
i = s.index("@triton.jit")
s = s[:i] + helper + s[i:]

# 2) kernel 签名：加指针 + constexpr
old_sig = """    b_scale_ptr,
    b_zp_ptr,"""
new_sig = """    b_scale_ptr,
    b_zp_ptr,
    mxfp4_lut_ptr,"""
assert old_sig in s, "sig anchor"
s = s.replace(old_sig, new_sig, 1)

old_ce = "    use_int4_w4a16: tl.constexpr,"
new_ce = "    use_int4_w4a16: tl.constexpr,\n    use_mxfp4_w4a16: tl.constexpr,"
assert old_ce in s, "constexpr anchor"
s = s.replace(old_ce, new_ce, 1)

# 3) 权重解码
old_dec = """        b = tl.load(b_ptrs)
        if use_int4_w4a16:
            b = (b >> b_shifter) & 0xF"""
new_dec = """        b = tl.load(b_ptrs)
        if use_mxfp4_w4a16:
            # e2m1 packed：每字节两个 nibble -> 查表（含符号位）
            b = tl.load(mxfp4_lut_ptr + (((b >> b_shifter) & 0xF)).to(tl.int32))
        elif use_int4_w4a16:
            b = (b >> b_shifter) & 0xF"""
assert old_dec in s, "decode anchor"
s = s.replace(old_dec, new_dec, 1)

# 4) 尺度解码（e8m0 -> float）
old_sc = """        b_scale = tl.load(b_scale_ptrs, mask=k_mask, other=k_other)
        b_scale = b_scale.to(tl.float32)"""
new_sc = """        b_scale = tl.load(b_scale_ptrs, mask=k_mask, other=k_other)
        if use_mxfp4_w4a16:
            # e8m0（uint8 指数）-> float32：2^(s-127) 正好等于 bitcast(s << 23)
            b_scale = (b_scale.to(tl.int32) << 23).to(tl.float32, bitcast=True)
        else:
            b_scale = b_scale.to(tl.float32)"""
assert old_sc in s, "scale anchor"
s = s.replace(old_sc, new_sc, 1)

# 5) 累加前的反量化
old_acc = """        # We accumulate along the K dimension.
        if has_zp:"""
new_acc = """        # We accumulate along the K dimension.
        if use_mxfp4_w4a16:
            b = (b * b_scale).to(compute_type)
        elif has_zp:"""
assert old_acc in s, "accum anchor"
s = s.replace(old_acc, new_acc, 1)

# 6) 调用点：传 LUT 指针与开关
old_call = """            use_int4_w4a16=use_int4_w4a16,"""
new_call = """            use_int4_w4a16=use_int4_w4a16,
            mxfp4_lut_ptr=_mxfp4_lut(B.device) if _MXFP4_W4A16 else B_scale,
            use_mxfp4_w4a16=_MXFP4_W4A16,"""
assert old_call in s, "call anchor"
s = s.replace(old_call, new_call, 1)

open(p, "w").write(s)
ast.parse(s)
print("mxfp4 kernel branches added")
