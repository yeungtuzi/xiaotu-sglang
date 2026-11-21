"""fp8 PLE 词表 gather：字节视角取行 -> 还原 fp8 -> 转 bf16 -> 乘 weight_scale。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/quantization/unquant.py"
s = open(P).read()
if "QFNMX_FP8_EMBED_SCALE" in s:
    print("already")
    raise SystemExit(0)
old = """            _w = layer.weight
            if _w.dtype in (getattr(torch, "float8_e4m3fn", None), getattr(torch, "float8_e5m2", None)):
                return _w.view(torch.uint8)[input_].view(_w.dtype)
            return _w[input_]"""
new = """            _w = layer.weight
            _fp8 = (getattr(torch, "float8_e4m3fn", None), getattr(torch, "float8_e5m2", None))
            if _w.dtype in _fp8:
                # QFNMX_FP8_EMBED_SCALE: MUSA 不能对 fp8 高级索引，先按字节 gather 再还原
                _rows = _w.view(torch.uint8)[input_].view(_w.dtype).to(torch.bfloat16)
                _sc = getattr(layer, "weight_scale", None)
                if _sc is not None:
                    _sc = _sc.to(torch.bfloat16)
                    if _sc.numel() > 1:
                        _rows = _rows * _sc[input_].unsqueeze(-1)
                    else:
                        _rows = _rows * _sc.reshape(())
                return _rows
            return _w[input_]"""
assert old in s, "anchor"
s = s.replace(old, new, 1)
open(P, "w").write(s)
ast.parse(s)
print("fp8 embed dequant+scale installed")
