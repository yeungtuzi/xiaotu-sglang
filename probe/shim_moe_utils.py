"""给 0.5.21 的 moe/utils.py 补 route_dropped_experts_to_local（fork mxfp4 依赖）。"""
F = "/home/mccuseradmin/s5000/sgl-0521/sglang/srt/layers/moe/utils.py"
s = open(F).read()
if "def route_dropped_experts_to_local" in s:
    print("already")
else:
    s += """

def route_dropped_experts_to_local(topk_weights, topk_ids):
    \"\"\"qfn 移植兼容层：把 -1（EP 丢弃/padding）映射到 expert 0 且权重 0。\"\"\"
    dropped = topk_ids < 0
    return topk_weights.masked_fill(dropped, 0), topk_ids.masked_fill(dropped, 0)
"""
    open(F, "w").write(s)
    import ast
    ast.parse(s)
    print("added")
