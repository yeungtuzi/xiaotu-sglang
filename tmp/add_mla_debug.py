import ast
p = "/h/sglang-qsa/python/sglang/kernels/ops/attention/dsv4/qfnmx_musa_ops.py"
s = open(p).read()
if "_MLA_DEBUG_DONE" in s:
    print("already"); raise SystemExit
s = s.replace("_PAGE_SIZE = int(", "_MLA_DEBUG_DONE = [False]\n_PAGE_SIZE = int(", 1)
old = """    _acc(q, k_cache, slots, lens, _PAGE_SIZE, float(softmax_scale), max_score, denom, acc, 0, 2)"""
new = """    if os.environ.get("QFNMX_MLA_DEBUG") == "1" and not _MLA_DEBUG_DONE[0]:
        _MLA_DEBUG_DONE[0] = True
        print(
            f"[qfnmx-mla-dec] q={tuple(q.shape)} slots={tuple(slots.shape)} "
            f"lens={lens[:4].tolist()} kcache={tuple(k_cache.shape)} dt={k_cache.dtype} "
            f"slot_min={int(slots.min())} slot_max={int(slots.max())} "
            f"extra={extra_k_cache is not None} sink={attn_sink is not None}",
            flush=True,
        )
    _acc(q, k_cache, slots, lens, _PAGE_SIZE, float(softmax_scale), max_score, denom, acc, 0, 2)"""
assert old in s
s = s.replace(old, new, 1)
ast.parse(s)
open(p, "w").write(s)
print("debug print added")
