import ast
# 1) store_v4 侧
p1 = "/h/sglang-qsa/python/sglang/kernels/ops/kvcache/qfnmx_store_v4.py"
s = open(p1).read()
if "_KVDBG_STORE" not in s:
    s = s.replace('''    block_stride = cache.stride(0)''','''    block_stride = cache.stride(0)
    if __import__("os").environ.get("QFNMX_KV_DEBUG") == "1" and not globals().get("_KVDBG_STORE"):
        globals()["_KVDBG_STORE"] = True
        print(
            f"[kvdbg store] shape={tuple(cache.shape)} stride={cache.stride()} "
            f"page_size={page_size} TOKEN_BYTES={TOKEN_BYTES} block_stride={block_stride} "
            f"idx_min={int(idx.min())} idx_max={int(idx.max())} T={T}",
            flush=True,
        )''')
    ast.parse(s)
    open(p1, "w").write(s)
    print("store debug added")

# 2) decode 侧
p2 = "/h/sglang-qsa/python/sglang/kernels/ops/attention/dsv4/qfnmx_musa_ops.py"
s = open(p2).read()
if "_KVDBG_DEC" not in s:
    s = s.replace('''    if k_cache.dtype != torch.uint8:''','''    if os.environ.get("QFNMX_KV_DEBUG") == "1" and not _KVDBG_DEC[0]:
        _KVDBG_DEC[0] = True
        print(
            f"[kvdbg dec] shape={tuple(k_cache.shape)} stride={k_cache.stride()} "
            f"dt={k_cache.dtype} page={_PAGE_SIZE} slots={slots[:6].tolist()} "
            f"lens={lens[:4].tolist()}",
            flush=True,
        )
    if k_cache.dtype != torch.uint8:''')
    s = s.replace("_MLA_DEBUG_DONE = [False]", "_MLA_DEBUG_DONE = [False]\n_KVDBG_DEC = [False]")
    ast.parse(s)
    open(p2, "w").write(s)
    print("decode debug added")
