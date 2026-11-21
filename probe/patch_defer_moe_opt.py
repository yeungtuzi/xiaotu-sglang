"""把强制 defer_moe_finalize=False 改为可开关（QFNMX_DEFER_MOE=1 时用 fork 逻辑）。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/layer_boundary/exit.py"
s = open(P).read()
if "QFNMX_DEFER_MOE_SWITCH" in s:
    print("already")
    raise SystemExit(0)
old = """        # QFNMX no defer: 0.5.16 没有 fork 的融合 consumer kernel，
        # 因此恒不推迟 finalize（MoE 块自己做 all-reduce，保持原生计算路径）
        defer_moe_finalize = False"""
new = """        # QFNMX_DEFER_MOE_SWITCH: 默认不推迟（原生路径）；QFNMX_DEFER_MOE=1 试跑 fork 的融合路径
        import os as _os

        if _os.environ.get("QFNMX_DEFER_MOE", "0") == "1":
            defer_moe_finalize = (
                self.plan.fusions is not None
                and self.plan.fusions.can_defer_finalize(self.plan, forward_batch)
            )
        else:
            defer_moe_finalize = False"""
assert old in s, "anchor"
s = s.replace(old, new, 1)
open(P, "w").write(s)
ast.parse(s)
print("defer switch added")
