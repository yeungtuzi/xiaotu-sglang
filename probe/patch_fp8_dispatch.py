import ast, os, shutil
F = "/home/mccuseradmin/s5000/sglang-qsa/python/sglang/srt/layers/moe/moe_runner/triton.py"
BAK = F + ".bak_fp8moe"
if not os.path.exists(BAK):
    shutil.copy2(F, BAK)
s = open(F).read()
if "SGLANG_MXFP4_FP8MOE" in s:
    print("already patched"); raise SystemExit
anchor = '''    from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput

    if quant_info.use_mxfp8 and is_hip() and is_gfx95_supported():'''
assert s.count(anchor) == 1, s.count(anchor)
new = '''    from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput

    # QFNMX: 全 FP8 计算通路（MUSA）：prefill 时把 MXFP4 权重按需 LUT 展开成 fp8，
    # 用厂商 fp8 bmm（365 TFLOPS，bf16 同形状 173）算 MoE。decode 仍走原路径
    # （T 小，展开开销占比过高）。开关：SGLANG_MXFP4_FP8MOE / _MIN_TOKENS / _CHUNK。
    if (
        os.environ.get("SGLANG_MXFP4_FP8MOE", "0") == "1"
        and quant_info.w13_weight.dtype == torch.uint8
        and dispatch_output.hidden_states.shape[0]
        >= int(os.environ.get("SGLANG_MXFP4_FP8MOE_MIN_TOKENS", "1024"))
    ):
        from sglang.kernels.ops.moe.mxfp4_fp8_moe import mxfp4_fp8_moe

        _tw, _ti, _ = dispatch_output.topk_output
        _out = mxfp4_fp8_moe(
            dispatch_output.hidden_states,
            quant_info.w13_weight,
            quant_info.w13_scale,
            quant_info.w2_weight,
            quant_info.w2_scale,
            _tw,
            _ti,
        )
        return StandardCombineInput(hidden_states=_out)

    if quant_info.use_mxfp8 and is_hip() and is_gfx95_supported():'''
s = s.replace(anchor, new, 1)
open(F, "w").write(s)
ast.parse(s)
print("patched dispatch")
