"""dump 第二个 GEMM 的输出 intermediate_cache3（sum_reduce 之前）。"""
import ast

p = ("/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/moe/"
     "moe_runner/triton_utils/fused_moe.py")
s = open(p).read()
if "QFNMX_FE_C3" in s:
    print("already"); raise SystemExit(0)
anchor = "    del intermediate_cache3\n"
assert s.count(anchor) == 1, s.count(anchor)
probe = '''    # QFNMX_FE_C3: 第二个 GEMM 的输出（sum_reduce 之前）
    import os as _os_c3

    if _os_c3.environ.get("QFNMX_FE_C3", "0") == "1":
        try:
            import torch as _t_c3

            if not bool(_t_c3.musa.is_current_stream_capturing()):
                globals()["_qfnmx_c3_ctr"] = globals().get("_qfnmx_c3_ctr", 0) + 1
                _t_c3.save(
                    {
                        "cache3": intermediate_cache3[
                            : num_tokens * topk
                        ].detach().float().cpu(),
                        "num_tokens": int(num_tokens),
                        "topk": int(topk),
                    },
                    "/home/mccuseradmin/s5000/probe/fec3_%d_%d.pt"
                    % (num_tokens, globals()["_qfnmx_c3_ctr"]),
                )
        except Exception as _e_c3:
            print("[QFNMX_FE_C3] 失败:", _e_c3, flush=True)

'''
s = s.replace(anchor, probe + anchor, 1)
ast.parse(s)
open(p + ".c3_bak", "w").write(open(p).read())
open(p, "w").write(s)
print("c3 dump installed")
