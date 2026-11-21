"""QFNMX_PLE_SCALE 控制 PLE 输出缩放（0=关闭 PLE）。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(p).read()
if "QFNMX_PLE_SCALE" in s:
    print("already"); raise SystemExit(0)
old = """        return embeddings.flatten(start_dim=-2)"""
new = """        try:  # QFNMX_PLE_SCALE
            import os as _ossc

            _sc = float(_ossc.environ.get("QFNMX_PLE_SCALE", "1"))
            if _sc != 1.0:
                embeddings = embeddings * _sc
        except Exception:
            pass
        return embeddings.flatten(start_dim=-2)"""
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new, 1)
ast.parse(s)
open(p, "w").write(s)
print("ple scale patch installed")
