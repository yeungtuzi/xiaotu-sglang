"""把 qfnmx_topk 挂到 fused_topk（env QFNMX_ROUTER=1）。先校验后写。"""
import ast
import shutil

SRC = "/home/mccuseradmin/s5000/probe/qfnmx_router.py"
DST = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/moe/qfnmx_router.py"
P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/moe/topk.py"
shutil.copyfile(SRC, DST)
ast.parse(open(DST).read())

s = open(P).read()
if "QFNMX_ROUTER" in s:
    print("already hooked")
    raise SystemExit(0)
old = """    M, _ = hidden_states.shape

    topk_weights = torch.empty("""
new = """    M, _ = hidden_states.shape
    # QFNMX_ROUTER: decode 小 M 用单 kernel 融合路由
    import os as _os_r

    if (
        _os_r.environ.get("QFNMX_ROUTER") == "1"
        and scoring_func == "softmax"
        and correction_bias is None
        and num_fused_shared_experts == 0
        and packed_out is None
        and M <= 8
        and gating_output.shape[-1] <= 1024
    ):
        from sglang.srt.layers.moe.qfnmx_router import qfnmx_topk

        return qfnmx_topk(hidden_states, gating_output, topk, renormalize)

    topk_weights = torch.empty("""
assert s.count(old) == 1, s.count(old)
s2 = s.replace(old, new, 1)
ast.parse(s2)
open(P, "w").write(s2)
print("router hooked")
