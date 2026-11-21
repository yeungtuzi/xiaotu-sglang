"""QFNMX_SKIP_MOE_AR=1 时跳过 post-experts 的二次 all-reduce（排查重复归约）。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/moe/utils.py"
s = open(p).read()
if "QFNMX_SKIP_MOE_AR" in s:
    print("already")
    raise SystemExit(0)
old = """    parallel = get_parallel()
    return _post_experts_sum("""
new = """    # QFNMX_SKIP_MOE_AR: 我们的共享专家路径已自行 AR，避免二次归约
    import os as _os

    if _os.environ.get("QFNMX_SKIP_MOE_AR", "0") == "1":
        return hidden_states
    parallel = get_parallel()
    return _post_experts_sum("""
assert old in s, "anchor"
s = s.replace(old, new, 1)
open(p, "w").write(s)
ast.parse(s)
print("skip-moe-ar switch added")
