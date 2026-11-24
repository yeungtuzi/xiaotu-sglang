p = "/h/sglang-qsa/python/sglang/kernels/ops/attention/dsv4/qfnmx_musa_ops.py"
s = open(p).read()
if "_PAGE_SIZE" in s:
    print("already"); raise SystemExit
s = s.replace("def flash_mla_with_kvcache_musa(", '''_PAGE_SIZE = int(os.environ.get("QFNMX_KV_PAGE_SIZE", "256"))


def flash_mla_with_kvcache_musa(''', 1)
# 去掉占位的 block_size/page_size 两行
s = s.replace('''    block_size = 1
    # block_size 由 cache 布局决定：k_cache 形状 [num_blocks, block_stride]，每 block 含 page_size 个 token
    page_size = getattr(k_cache, "shape", [0, 0])[0] and 1 or 1

''', "")
open(p, "w").write(s)
print("page size defined")
