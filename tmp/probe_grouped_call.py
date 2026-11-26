import torch, time, statistics
D = torch.device('musa')
G, M, K, N = 8, 128, 512, 256
a = torch.randn(G * M, K, dtype=torch.bfloat16, device=D)
b = torch.randn(G, K, N, dtype=torch.bfloat16, device=D)
offs_t = torch.arange(1, G + 1, dtype=torch.int32, device=D) * M
offs0 = torch.arange(0, G, dtype=torch.int32, device=D) * M

cands = [
    ('offs_cum_int32', lambda: torch._grouped_mm(a, b, offs_t)),
    ('offs_start_int32', lambda: torch._grouped_mm(a, b, offs0)),
    ('no_offs', lambda: torch._grouped_mm(a, b)),
    ('with_out_dtype', lambda: torch._grouped_mm(a, b, offs_t, None, torch.bfloat16)),
]
for name, fn in cands:
    try:
        out = fn()
        ref = torch.cat([torch.mm(a[g * M:(g + 1) * M], b[g]) for g in range(G)], 0)
        err = (out.float() - ref.float()).abs().max().item()
        print(name, 'OK shape', tuple(out.shape), 'dtype', out.dtype, 'maxerr', round(err, 5), flush=True)
    except Exception as e:
        print(name, 'FAIL', type(e).__name__, str(e)[:200], flush=True)
