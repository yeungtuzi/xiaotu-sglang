"""在第一 GEMM 之后 dump intermediate_cache1。"""
import ast

p = ("/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/moe/"
     "moe_runner/triton_utils/fused_moe.py")
s = open(p).read()
if "QFNMX_FE_MID" in s:
    print("already"); raise SystemExit(0)
anchor = "        intermediate_cache1[: num_tokens * topk].view(num_tokens, topk, N),"
assert s.count(anchor) == 1, s.count(anchor)
probe = '''        # QFNMX_FE_MID: 第一 GEMM 之后的中间结果（按原始槽位）
        import os as _os_mid

        if _os_mid.environ.get("QFNMX_FE_MID", "0") == "1":
            try:
                import torch as _t_mid

                if not bool(_t_mid.musa.is_current_stream_capturing()):
                    globals()["_qfnmx_mid_ctr"] = globals().get("_qfnmx_mid_ctr", 0) + 1
                    _t_mid.save(
                        {
                            "cache1": intermediate_cache1[
                                : num_tokens * topk
                            ].detach().float().cpu(),
                            "num_tokens": int(num_tokens),
                            "topk": int(topk),
                        },
                        "/home/mccuseradmin/s5000/probe/fem_%d_%d.pt"
                        % (num_tokens, globals()["_qfnmx_mid_ctr"]),
                    )
            except Exception as _e_mid:
                print("[QFNMX_FE_MID] 失败:", _e_mid, flush=True)
'''
s = s.replace(anchor, probe + anchor, 1)
ast.parse(s)
open(p + ".fem_bak", "w").write(open(p).read())
open(p, "w").write(s)
print("fe mid dump installed")
