import ast, os

def patch(path, anchor, insert, once_flag, tag):
    s = open(path).read()
    if once_flag in s:
        print(path, "already"); return
    assert anchor in s, f"{tag}: anchor missing"
    s = s.replace(anchor, insert + anchor, 1)
    ast.parse(s)
    open(path, "w").write(s)
    print(path, "patched", tag)

# (a) store 侧
patch(
    "/h/sglang-qsa/python/sglang/kernels/ops/kvcache/qfnmx_store_v4.py",
    "    block_stride = cache.stride(0)",
    '''    if __import__("os").environ.get("QFNMX_WHO_READS") == "1" and not globals().get("_WR_STORE"):
        globals()["_WR_STORE"] = True
        print(f"[who] store cache ptr={cache.data_ptr()} shape={tuple(cache.shape)} "
              f"stride={cache.stride()} page_size={page_size} T={T}", flush=True)

''',
    "_WR_STORE", "store")

# (b) 反量化读者侧
patch(
    "/h/sglang-qsa/python/sglang/kernels/ops/attention/dsv4/dequant_k_cache.py",
    "    # The buffer's dtype is whatever the pool exposes (often bf16); the",
    '''    if __import__("os").environ.get("QFNMX_WHO_READS") == "1" and not globals().get("_WR_DEQ"):
        globals()["_WR_DEQ"] = True
        _q = quant_k_cache.view(torch.uint8)
        print(f"[who] dequant cache ptr={quant_k_cache.data_ptr()} shape={tuple(_q.shape)} "
              f"page_size={page_size} s_off={page_size * 576} n_tokens={page_table_1_flattened.shape[0]}",
              flush=True)

''',
    "_WR_DEQ", "dequant")

# (c) MoE 路由分布
p = "/h/sglang-qsa/python/sglang/srt/layers/moe/qfnmx_cpu_moe.py"
s = open(p).read()
if "_MOE_ROUTE_DBG" not in s:
    old = '''    mode = os.environ.get("QFNMX_MOE_MODE", "decode_cpu")'''
    new = '''    if os.environ.get("QFNMX_WHO_READS") == "1":
        _r = _MOE_ROUTE_DBG[0] = _MOE_ROUTE_DBG[0] + 1
        if _r <= 200:
            _u = torch.unique(topk_output.topk_ids.reshape(-1))
            print(f"[who] moe call#{_r} T={hidden_states.numel() // hidden_states.shape[-1]} "
                  f"uniq_experts={_u.numel()}", flush=True)
    mode = os.environ.get("QFNMX_MOE_MODE", "decode_cpu")'''
    assert old in s, "moe anchor"
    s = s.replace(old, new, 1)
    s = s.replace("_BULK_TIMING = {", "_MOE_ROUTE_DBG = [0]\n_BULK_TIMING = {", 1)
    ast.parse(s)
    open(p, "w").write(s)
    print(p, "patched route")
