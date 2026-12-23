"""qwen4 顶层模型引用 language_model_only，0.5.16 基类未定义 -> 默认 True（纯文本）。"""
p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(p).read()
if "language_model_only" not in s:
    print("no reference")
    raise SystemExit(0)
n = s.count("not self.language_model_only")
s = s.replace("not self.language_model_only", 'not getattr(self, "language_model_only", True)')
open(p, "w").write(s)
import ast
ast.parse(s)
print("patched refs:", n)
