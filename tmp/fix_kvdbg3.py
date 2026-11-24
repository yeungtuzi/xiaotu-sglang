import ast

p = "/h/sglang-qsa/python/sglang/kernels/ops/attention/dsv4/qfnmx_musa_ops.py"
s = open(p).read()
bad_start = '    if os.environ.get("QFNMX_KV_DEBUG") == "1" and not _KVDBG_DEC[0]:'
bad_end = '    if k_cache.dtype != torch.uint8:'
i = s.index(bad_start)
j = s.index(bad_end, i)
good = (
    '    if os.environ.get("QFNMX_KV_DEBUG") == "1" and not _KVDBG_DEC[0]:\n'
    '        _KVDBG_DEC[0] = True\n'
    '        print(\n'
    '            f"[kvdbg dec] shape={tuple(k_cache.shape)} stride={k_cache.stride()} "\n'
    '            f"dt={k_cache.dtype} page={_PAGE_SIZE} "\n'
    '            f"idx={indices[:6].tolist() if indices is not None else None}",\n'
    '            flush=True,\n'
    '        )\n'
)
s = s[:i] + good + s[j:]
ast.parse(s)
open(p, "w").write(s)
print("kvdbg repaired")
