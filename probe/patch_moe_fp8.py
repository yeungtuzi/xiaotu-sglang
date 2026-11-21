"""fork: 在 mxfp4 LUT MoE kernel 上增加 FP8(e4m3) 计算路径（env: SGLANG_MXFP4_FP8_MOE=1）。

只改 dot 的输入 dtype：B 仍由打包 nibble + e8m0 尺度**在计算时**动态 LUT 反量化，
A 直接量化为 e4m3，累加仍为 FP32。不做任何预反量化、不产生 bf16 权重副本。
"""
import ast
import pathlib
import shutil

F = pathlib.Path(
    "/home/mccuseradmin/s5000/sglang-qsa/python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py"
)
s = F.read_text()
if "_qfn_fp8_moe" in s:
    print("already patched")
    raise SystemExit

# 1) 模块级开关
anchor = "_MXFP4_W4A16 = False"
assert s.count(anchor) == 1
s = s.replace(
    anchor,
    anchor + '\n_MXFP4_FP8 = os.environ.get("SGLANG_MXFP4_FP8_MOE", "0") == "1"  # _qfn_fp8_moe',
    1,
)
if "\nimport os\n" not in s:
    s = s.replace("from __future__ import annotations", "from __future__ import annotations\n\nimport os", 1)

# 2) kernel 签名加 constexpr
sig_anchor = "    use_mxfp4_w4a16: tl.constexpr,"
assert s.count(sig_anchor) == 1, s.count(sig_anchor)
s = s.replace(sig_anchor, sig_anchor + "\n    USE_MXFP4_FP8: tl.constexpr,", 1)

# 3) dot 分支：FP8 时 A/B 都转 e4m3
dot_anchor = """        if use_mxfp4_w4a16:
            b = (b * b_scale).to(compute_type)"""
assert s.count(dot_anchor) == 1
s = s.replace(
    dot_anchor,
    """        if use_mxfp4_w4a16:
            if USE_MXFP4_FP8:  # _qfn_fp8_moe: LUT 解出的 e2m1×2^e 值在 e4m3 中可精确表示
                b = (b * b_scale).to(tl.float8e4nv)
                a = a.to(tl.float8e4nv)
            else:
                b = (b * b_scale).to(compute_type)""",
    1,
)

# 4) 调用点传参
call_anchor = "            use_mxfp4_w4a16=_MXFP4_W4A16,"
assert s.count(call_anchor) == 1
s = s.replace(call_anchor, call_anchor + "\n            USE_MXFP4_FP8=_MXFP4_FP8,", 1)

ast.parse(s)
shutil.copy(F, str(F) + ".bak_qfn_fp8moe")
F.write_text(s)
print("moe fp8 patch applied")
