"""MUSA: fp8 权重不能高级索引 -> 用 uint8 视图 gather 再还原 fp8。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/quantization/unquant.py"
s = open(P).read()
if "QFNMX_FP8_EMBED" in s:
    print("already")
    raise SystemExit(0)
old = """        if _os_emb.environ.get("QFNMX_MUSA_EMBED", "1") == "1":
            return layer.weight[input_]"""
new = """        # QFNMX_FP8_EMBED
        if _os_emb.environ.get("QFNMX_MUSA_EMBED", "1") == "1":
            _w = layer.weight
            if _w.dtype in (getattr(torch, "float8_e4m3fn", None), getattr(torch, "float8_e5m2", None)):
                return _w.view(torch.uint8)[input_].view(_w.dtype)
            return _w[input_]"""
assert old in s, "anchor"
s = s.replace(old, new, 1)
if "import torch" not in s.split("class ")[0]:
    s = "import torch\n" + s
open(P, "w").write(s)
ast.parse(s)
print("fp8 embed gather installed")
