"""PLE 关闭时，load_weights 里所有 .ple. 权重一律跳过（含 weight_scale 断言）。"""
p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(p).read()
if "QFNMX skip ple names" in s:
    print("already")
    raise SystemExit(0)
old = """                    if is_expert_weight:
                        continue"""
new = """                    if is_expert_weight:
                        continue
                    # QFNMX skip ple names
                    import os as _os

                    if (
                        _os.environ.get("QFNMX_DISABLE_PLE", "0") == "1"
                        and ".ple." in name
                    ):
                        continue"""
assert old in s
s = s.replace(old, new, 1)
open(p, "w").write(s)
import ast
ast.parse(s)
print("ple names skip added")
