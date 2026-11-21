"""在 fused_experts 入口 dump 路由输入（带 graph-capture 守卫）。"""
import ast
import shutil

p = ("/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/moe/"
     "moe_runner/triton_utils/fused_moe.py")
shutil.copy(p + ".fe_bak", p)   # 先回滚
s = open(p).read()
assert "QFNMX_FE_DUMP" not in s
anchor = "def fused_experts(\n"
assert s.count(anchor) == 1
idx = s.index(anchor)
body_start = s.index("):\n", idx) + 3
probe = '''    # QFNMX_FE_DUMP: 落盘 fused_experts 收到的路由输入（capture 期间跳过）
    import os as _os_fe

    if _os_fe.environ.get("QFNMX_FE_DUMP", "0") == "1":
        try:
            import torch as _t_fe

            _cap = False
            try:
                _cap = bool(_t_fe.musa.is_current_stream_capturing())
            except Exception:
                _cap = False
            if not _cap:
                globals()["_qfnmx_fe_ctr"] = globals().get("_qfnmx_fe_ctr", 0) + 1
                _t_fe.save(
                    {
                        "topk_weights": topk_output.topk_weights.detach().float().cpu(),
                        "topk_ids": topk_output.topk_ids.detach().cpu(),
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
open(p, "w").write(s)
print("guarded fe dump installed")
