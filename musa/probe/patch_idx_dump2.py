"""修正 idx dump（去掉未定义的 topk）。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/qsa/sparse_attn.py"
s = open(p).read()
old = '''                    {"idx": indices.detach().cpu(), "cu": cu_seqlens.detach().cpu(),
                     "topk": int(topk)},'''
new = '''                    {"idx": indices.detach().cpu(), "cu": cu_seqlens.detach().cpu()},'''
if s.count(old) != 1:
    print("anchor count", s.count(old)); raise SystemExit(1)
s = s.replace(old, new, 1)
ast.parse(s)
open(p, "w").write(s)
print("fixed")
