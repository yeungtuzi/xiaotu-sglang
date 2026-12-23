"""把 0.5.16 的层类选择改为 self.decoder_layer_types（上游/ fork 的钩子），不触碰计算路径。"""
p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen3_5.py"
s = open(p).read()
if "decoder_layer_types" in s:
    print("already patched")
    raise SystemExit(0)
old = "layer_class = ALL_DECODER_LAYER_TYPES[layer_type]"
new = 'layer_class = getattr(self, "decoder_layer_types", ALL_DECODER_LAYER_TYPES)[layer_type]'
n = s.count(old)
s = s.replace(old, new)
open(p, "w").write(s)
import ast
ast.parse(s)
print("patched get_layer lookups:", n)
