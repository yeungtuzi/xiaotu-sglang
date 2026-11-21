"""QFNMX_DISABLE_PLE=1 时在模型侧硬关 PLE（has_ple=False）。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(P).read()
if "QFNMX_PLE_HARD_OFF" in s:
    print("already")
    raise SystemExit(0)
old = """        self.ple_ngram_size = int(config.ngram_size) if self.has_ple else None"""
new = """        # QFNMX_PLE_HARD_OFF: 环境变量关掉时彻底不走 PLE 路径
        import os as _os_ple

        if _os_ple.environ.get("QFNMX_DISABLE_PLE", "0") == "1":
            self.has_ple = False
        self.ple_ngram_size = int(config.ngram_size) if self.has_ple else None"""
assert old in s, "anchor"
s = s.replace(old, new, 1)
open(P, "w").write(s)
ast.parse(s)
print("PLE hard-off switch added")
