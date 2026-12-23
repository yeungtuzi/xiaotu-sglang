"""把 fork 的 pool.layer_router.read(id).key()/value() 映射到 MUSA 的 get_key_buffer/get_value_buffer。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py"
s = open(p).read()
if "layer_router" not in s:
    print("nothing to do")
    raise SystemExit(0)
n = s.count("pool.layer_router.read(")
s = s.replace("pool.layer_router.read(layer.layer_id).key()", "pool.get_key_buffer(layer.layer_id)")
s = s.replace("pool.layer_router.read(layer.layer_id).value()", "pool.get_value_buffer(layer.layer_id)")
left = s.count("layer_router")
open(p, "w").write(s)
ast.parse(s)
print("replaced:", n, "remaining:", left)
