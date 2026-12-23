"""MUSA: torch.embedding(index_select) 不支持，改用高级索引。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/quantization/unquant.py"
s = open(P).read()
if "QFNMX_MUSA_EMBED" in s:
    print("already")
    raise SystemExit(0)
old = """        return F.embedding(input_, layer.weight)"""
new = """        # QFNMX_MUSA_EMBED: MUSA 后端的 torch.embedding 走 index_select（不支持），改高级索引
        import os as _os_emb

        if _os_emb.environ.get("QFNMX_MUSA_EMBED", "1") == "1":
            return layer.weight[input_]
        return F.embedding(input_, layer.weight)"""
assert old in s, "anchor"
s = s.replace(old, new, 1)
open(P, "w").write(s)
ast.parse(s)
print("musa embedding path installed")
