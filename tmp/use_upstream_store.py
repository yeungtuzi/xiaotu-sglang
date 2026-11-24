import ast
p = "/h/sglang-qsa/python/sglang/kernels/ops/attention/dsv4/qfnmx_musa_ops.py"
s = open(p).read()
old = '''    from sglang.kernels.ops.attention.dsv4.rope import apply_rotary_emb_triton
    from sglang.kernels.ops.kvcache.qfnmx_store_v4 import store_v4'''
new = '''    from sglang.kernels.ops.attention.dsv4.rope import apply_rotary_emb_triton
    from sglang.kernels.ops.kvcache.qfnmx_store_v4 import store_v4
    from sglang.kernels.ops.kvcache.triton_store_cache import triton_fused_store_flashmla'''
assert old in s
s = s.replace(old, new, 1)

old2 = '''    store_v4(normed, kvcache, out_loc, page_size)'''
new2 = '''    if __import__("os").environ.get("QFNMX_STORE_UPSTREAM", "1") == "1":
        # 用 qsa 自带的 Triton 分块布局写入（在 MUSA 上实测可运行）：
        # block = [page_size*576 数据][page_size*8 scale][page_size 填充]
        triton_fused_store_flashmla(normed, kvcache, out_loc, page_size)
    else:
        store_v4(normed, kvcache, out_loc, page_size)'''
assert old2 in s
s = s.replace(old2, new2, 1)
ast.parse(s)
open(p, "w").write(s)
print("upstream store wired (default on)")
