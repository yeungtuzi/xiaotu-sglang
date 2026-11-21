"""把 pair 中心 decode MoE 集成进 fused_experts（env QFNMX_MOE_PAIR）。"""
import ast
import shutil

SRC = "/home/mccuseradmin/s5000/probe/decode_moe_mxfp4.py"
DST = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/kernels/ops/moe/decode_moe_mxfp4.py"
P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py"

# 1) 模块落树（去掉 __main__ 测试入口）
code = open(SRC).read().split('def _test():')[0]
code += '''

def pair_fused_experts(x, w13, w2, topk_weights, topk_ids, s13, s2, scaling=1.0):
    """QFNMX_MOE_PAIR: decode 的 pair 中心 MXFP4 MoE。"""
    out = decode_moe_mxfp4(x, topk_ids, topk_weights, w13, s13, w2, s2)
    if scaling != 1.0:
        out = out * scaling
    return out
'''
open(DST, "w").write(code)
ast.parse(code)
print("module written:", DST)

# 2) fused_experts 入口挂分支
s = open(P).read()
if "QFNMX_MOE_PAIR" in s:
    print("already hooked")
    raise SystemExit(0)
old = """    topk_weights, topk_ids, _ = topk_output
    filter_expert = ("""
new = """    topk_weights, topk_ids, _ = topk_output
    # QFNMX_MOE_PAIR: decode（小 M）走 pair 中心 MXFP4 GEMV
    import os as _os_pair

    if (
        _os_pair.environ.get("QFNMX_MOE_PAIR", "0") == "1"
        and not use_fp8_w8a8
        and not use_int8_w8a8
        and not use_int8_w8a16
        and block_shape is not None
        and w1.dtype == torch.uint8
        and w1_zp is None
        and b1 is None
        and b2 is None
        and w1_scale is not None
        and w2_scale is not None
        and getattr(moe_runner_config, "is_gated", True)
        and not moe_runner_config.inplace
        and not moe_runner_config.no_combine
        and not moe_runner_config.apply_router_weight_on_input
        and hidden_states.shape[0] <= 8
        and w1.shape[1] * 2 <= 4096
    ):
        from sglang.kernels.ops.moe.decode_moe_mxfp4 import pair_fused_experts

        return pair_fused_experts(
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            w1_scale,
            w2_scale,
            float(getattr(moe_runner_config, "routed_scaling_factor", 1.0) or 1.0),
        )
    filter_expert = ("""
assert s.count(old) == 1, "anchor"
s = s.replace(old, new, 1)
open(P, "w").write(s)
ast.parse(s)
print("hooked fused_experts")
