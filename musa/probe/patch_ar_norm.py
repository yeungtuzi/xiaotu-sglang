"""在 MoE 的两处 AR 前后打印范数（env QFNMX_AR_NORM=1，只 layer 0）。"""
import ast

Q = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen2_moe.py"
U = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/moe/utils.py"

s = open(Q).read()
if "QFNMX_AR_NORM" in s:
    print("already")
    raise SystemExit(0)
old = """                # QFNMX: 只 reduce 路由部分，共享专家是复制式（各 rank 相同）
                final_hidden_states = tensor_model_parallel_all_reduce(
                    final_hidden_states
                )"""
new = """                # QFNMX: 只 reduce 路由部分，共享专家是复制式（各 rank 相同）
                # QFNMX_AR_NORM: 归约前后范数
                import os as _os_an

                if _os_an.environ.get("QFNMX_AR_NORM") == "1" and getattr(self, "layer_id", -1) == 0:
                    print("[AR_NORM qwen2_moe:650] before=%.4f mean=%.5f"
                          % (float(final_hidden_states.float().norm()), float(final_hidden_states.float().mean())), flush=True)
                final_hidden_states = tensor_model_parallel_all_reduce(
                    final_hidden_states
                )
                if _os_an.environ.get("QFNMX_AR_NORM") == "1" and getattr(self, "layer_id", -1) == 0:
                    print("[AR_NORM qwen2_moe:650] after =%.4f mean=%.5f"
                          % (float(final_hidden_states.float().norm()), float(final_hidden_states.float().mean())), flush=True)"""
assert s.count(old) == 1, s.count(old)
s2 = s.replace(old, new, 1)
ast.parse(s2)
open(Q, "w").write(s2)

u = open(U).read()
old2 = """    if reduce_ep and reduce_tp and can_merge_post_experts_all_reduce():
        return tensor_model_parallel_all_reduce(hidden_states)"""
new2 = """    if reduce_ep and reduce_tp and can_merge_post_experts_all_reduce():
        return tensor_model_parallel_all_reduce(hidden_states)
    # QFNMX_AR_NORM
    import os as _os_an2

    _an = _os_an2.environ.get("QFNMX_AR_NORM") == "1"
    if _an:
        print("[AR_NORM utils:791] before=%.4f reduce_ep=%s reduce_tp=%s"
              % (float(hidden_states.float().norm()), reduce_ep, reduce_tp), flush=True)"""
assert u.count(old2) == 1, u.count(old2)
u2 = u.replace(old2, new2, 1)
ast.parse(u2)
open(U, "w").write(u2)
print("ar norm probes installed")
