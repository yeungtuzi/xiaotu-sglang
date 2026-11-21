import ast, os, shutil
F = "/home/mccuseradmin/s5000/sglang-qsa/python/sglang/srt/layers/moe/moe_runner/triton.py"
s = open(F).read()
if "mxfp4_moe_decode" in s:
    print("already"); raise SystemExit
anchor = '''    if (
        os.environ.get("SGLANG_MXFP4_FP8MOE", "0") == "1"'''
new = '''    # QFNMX: decode 专用 packed-GEMV（寄存器内 LUT 解码，零主机同步、零全局缓冲）。
    # 实测 151 µs/层 vs 框架内核 1.58 ms/层；fp8 张量核版在 M/N=1 时更慢（491 µs），
    # 故 decode 走标量 FMA 而 prefill 走 fp8 张量核。
    if (
        os.environ.get("SGLANG_MXFP4_FP8MOE", "0") == "1"
        and quant_info.w13_weight.dtype == torch.uint8
        and dispatch_output.hidden_states.shape[0] * dispatch_output.topk_output[1].shape[1]
        <= int(os.environ.get("SGLANG_MXFP4_DECODE_SLOTS", "64"))
    ):
        from sglang.kernels.ops.moe.mxfp4_decode_gemv import mxfp4_moe_decode

        _tw, _ti, _ = dispatch_output.topk_output
        return StandardCombineInput(hidden_states=mxfp4_moe_decode(
            dispatch_output.hidden_states,
            quant_info.w13_weight, quant_info.w13_scale,
            quant_info.w2_weight, quant_info.w2_scale,
            _tw, _ti,
        ))

    if (
        os.environ.get("SGLANG_MXFP4_FP8MOE", "0") == "1"'''
assert s.count(anchor) == 1
s = s.replace(anchor, new, 1)
open(F, "w").write(s)
ast.parse(s)
print("patched decode gemv")
