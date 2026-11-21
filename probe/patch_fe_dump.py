"""在 fused_experts 入口 dump topk_ids/topk_weights。"""
import ast

p = ("/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/moe/"
     "moe_runner/triton_utils/fused_moe.py")
s = open(p).read()
if "QFNMX_FE_DUMP" in s:
    print("already"); raise SystemExit(0)
anchor = "def fused_experts(\n"
assert s.count(anchor) == 1, s.count(anchor)
idx = s.index(anchor)
# 找到函数体第一条语句（docstring 之后）的缩进位置
body_start = s.index("):\n", idx) + 3
probe = '''    # QFNMX_FE_DUMP: 落盘 fused_experts 收到的路由输入
    import os as _os_fe

    if _os_fe.environ.get("QFNMX_FE_DUMP", "0") == "1":
        try:
            import torch as _t_fe

            globals()["_qfnmx_fe_ctr"] = globals().get("_qfnmx_fe_ctr", 0) + 1
            _tw = topk_output.topk_weights
            _ti = topk_output.topk_ids
            _t_fe.save(
                {
                    "topk_weights": _tw.detach().float().cpu(),
                    "topk_ids": _ti.detach().cpu(),
                    "hidden": hidden_states.detach().float().cpu(),
                    "w1_shape": tuple(w1.shape),
                    "w2_shape": tuple(w2.shape),
                },
                "/home/mccuseradmin/s5000/probe/fe_%d_%d.pt"
                % (hidden_states.shape[0], globals()["_qfnmx_fe_ctr"]),
            )
        except Exception as _e_fe:
            print("[QFNMX_FE_DUMP] 失败:", _e_fe, flush=True)

'''
s = s[:body_start] + probe + s[body_start:]
ast.parse(s)
open(p + ".fe_bak", "w").write(open(p).read())
open(p, "w").write(s)
print("fe dump installed")
