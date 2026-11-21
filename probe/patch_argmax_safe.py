"""修 argmax_triton_musa：int32 偏移 + 失败回退 torch.argmax。"""
p = "/home/mccuseradmin/s5000/sglang-qsa/python/sglang/kernels/ops/sampling/argmax_triton_musa.py"
s = open(p).read()
s = s.replace("    base = row.to(tl.int64) * n_cols", "    base = row * n_cols")
old = '''    n_rows, n_cols = logits.shape
    out = torch.empty((n_rows,), dtype=torch.int64, device=logits.device)
    BLOCK = 1024
    _row_argmax_kernel[(n_rows,)](logits, out, n_cols, BLOCK=BLOCK)
    return out'''
new = '''    n_rows, n_cols = logits.shape
    logits = logits.contiguous()
    try:
        out = torch.empty((n_rows,), dtype=torch.int64, device=logits.device)
        _row_argmax_kernel[(n_rows,)](logits, out, n_cols, BLOCK=1024)
        return out
    except Exception as e:  # MUSA Triton 非法访存时回退
        print(f"QFNMX row_argmax triton failed ({e}); fallback torch.argmax", flush=True)
        return torch.argmax(logits, dim=-1)'''
if old in s:
    s = s.replace(old, new)
open(p, "w").write(s)
print("patched:", ("row * n_cols" in s), ("fallback torch.argmax" in s))
