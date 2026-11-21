"""把无条件的诊断插桩改为 env 门控（默认关闭）。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(P).read()
if "QFNMX_LAYER_PROBE_GATED" in s:
    print("already")
    raise SystemExit(0)

old = """            if i in (0, 1, 2, 3, 47):
                _seen = getattr(self, "_qfnmx_layer_seen", None)"""
new = """            if i in (0, 1, 2, 3, 47) and __import__("os").environ.get(
                "QFNMX_LAYER_PROBE", "0"
            ) == "1":  # QFNMX_LAYER_PROBE_GATED
                _seen = getattr(self, "_qfnmx_layer_seen", None)"""
assert old in s, "layer probe anchor"
s = s.replace(old, new, 1)
open(P, "w").write(s)
ast.parse(open(P).read())
print("layer probe gated")
