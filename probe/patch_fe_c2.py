"""dump intermediate_cache2（第二个 GEMM 的激活输入）。"""
import ast

p = ("/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/moe/"
     "moe_runner/triton_utils/fused_moe.py")
s = open(p).read()
if "QFNMX_FE_C2" in s:
    print("already"); raise SystemExit(0)
anchor = "    # LoRA hooks force the second kernel to write to intermediate_cache3 so\n"
assert s.count(anchor) == 1, s.count(anchor)
probe = '''    # QFNMX_FE_C2: 第二个 GEMM 的激活输入
    import os as _os_c2

    if _os_c2.environ.get("QFNMX_FE_C2", "0") == "1":
        try:
            import torch as _t_c2

            if not bool(_t_c2.musa.is_current_stream_capturing()):
                globals()["_qfnmx_c2_ctr"] = globals().get("_qfnmx_c2_ctr", 0) + 1
                _c2v = intermediate_cache2
                if isinstance(_c2v, tuple):
                    _c2v = _c2v[0]
                _t_c2.save(
                    {
                        "cache2": _c2v[: num_tokens * topk].detach().float().cpu(),
                        "num_tokens": int(num_tokens),
                        "topk": int(topk),
                    },
                    "/home/mccuseradmin/s5000/probe/fec2_%d_%d.pt"
                    % (num_tokens, globals()["_qfnmx_c2_ctr"]),
                )
        except Exception as _e_c2:
            print("[QFNMX_FE_C2] 失败:", _e_c2, flush=True)

'''
s = s.replace(anchor, probe + anchor, 1)
ast.parse(s)
open(p + ".c2_bak", "w").write(open(p).read())
open(p, "w").write(s)
print("c2 dump installed")
