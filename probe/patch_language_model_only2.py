"""把所有 self.language_model_only 统一改成 getattr 兜底。"""
p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(p).read()
n = s.count("self.language_model_only")
s = s.replace("getattr(self, \"language_model_only\", True)", "@@KEEP@@")
s = s.replace("self.language_model_only", 'getattr(self, "language_model_only", True)')
s = s.replace("@@KEEP@@", 'getattr(self, "language_model_only", True)')
open(p, "w").write(s)
import ast
ast.parse(s)
print("replaced:", n)
