"""QFNMX_PLE_OFFLOAD=1 时启用 PLE 词表 host-offload（pinned），大幅省显存。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(P).read()
if "QFNMX_PLE_OFFLOAD_ENV" in s:
    print("already")
    raise SystemExit(0)
old = """        offload_embedding = bool(config.ple_offload_embedding)"""
new = """        # QFNMX_PLE_OFFLOAD_ENV: 环境变量打开 PLE 词表 host-offload（省显存）
        import os as _os_off

        offload_embedding = bool(config.ple_offload_embedding) or (
            _os_off.environ.get("QFNMX_PLE_OFFLOAD", "0") == "1"
        )"""
assert old in s, "anchor"
s = s.replace(old, new, 1)
open(P, "w").write(s)
ast.parse(s)
print("ple offload env switch added")
