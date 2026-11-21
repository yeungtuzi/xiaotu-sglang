"""精确反向替换，移除 AR_NORM 探针。"""
import ast

Q = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen2_moe.py"
U = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/moe/utils.py"

s = open(Q).read()
blk_q = """                # QFNMX_AR_NORM: 归约前后范数
                import os as _os_an

                if _os_an.environ.get("QFNMX_AR_NORM") == "1" and getattr(self, "layer_id", -1) == 0:
                    print("[AR_NORM qwen2_moe:650] before=%.4f mean=%.5f"
                          % (float(final_hidden_states.float().norm()), float(final_hidden_states.float().mean())), flush=True)
"""
blk_q2 = """                if _os_an.environ.get("QFNMX_AR_NORM") == "1" and getattr(self, "layer_id", -1) == 0:
                    print("[AR_NORM qwen2_moe:650] after =%.4f mean=%.5f"
                          % (float(final_hidden_states.float().norm()), float(final_hidden_states.float().mean())), flush=True)
"""
n = s.count(blk_q) + s.count(blk_q2)
s2 = s.replace(blk_q, "").replace(blk_q2, "")

u = open(U).read()
blk_u = """    # QFNMX_AR_NORM
    import os as _os_an2

    _an = _os_an2.environ.get("QFNMX_AR_NORM") == "1"
    if _an:
        print("[AR_NORM utils:791] before=%.4f reduce_ep=%s reduce_tp=%s"
              % (float(hidden_states.float().norm()), reduce_ep, reduce_tp), flush=True)
"""
m = u.count(blk_u)
u2 = u.replace(blk_u, "")

print("matched qwen=%d utils=%d" % (n, m))
if n:
    ast.parse(s2)
    open(Q, "w").write(s2)
if m:
    ast.parse(u2)
    open(U, "w").write(u2)
print("revert done; remaining markers:",
      open(Q).read().count("QFNMX_AR_NORM") + open(U).read().count("QFNMX_AR_NORM"))
