"""单测 MUSA Triton argmax kernel 的正确性与可用性。"""
import torch
import torchada  # noqa: F401

from sglang.kernels.ops.sampling.argmax_triton_musa import row_argmax

torch.manual_seed(0)
ok = True
for rows, cols in ((1, 151936), (4, 151936), (2, 4096), (3, 1000)):
    x = torch.randn(rows, cols, device="musa", dtype=torch.bfloat16)
    got = row_argmax(x).cpu()
    exp = x.float().argmax(dim=-1).cpu()
    match = bool((got == exp).all())
    ok = ok and match
    print(f"rows={rows} cols={cols} match={match} got={got[:4].tolist()} exp={exp[:4].tolist()}")
print("ARGMAX_TRITON_OK" if ok else "ARGMAX_TRITON_FAIL")
