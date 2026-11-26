import os, sys, time, torch
sys.path.insert(0, "/h/sglang-qsa/python")
from sglang.kernels.ops.attention.dsv4.rope import apply_rotary_emb_triton
from sglang.kernels.ops.attention.dsv4.qfnmx_q_fused import q_norm_rope_fused

dev = "musa"
torch.manual_seed(0)
T, H, D = int(os.environ.get("T", "1")), 16, 576
RP = 32
q = torch.randn(T, H, D, dtype=torch.bfloat16, device=dev)
freqs = torch.randn(T, RP, dtype=torch.complex64, device=dev)
pos = torch.arange(T, dtype=torch.int64, device=dev)
eps = 1e-6

def ref(x, out):
    v = x.to(torch.float32).pow(2).mean(dim=-1, keepdim=True)
    n = (x.to(torch.float32) * torch.rsqrt(v + eps)).to(x.dtype)
    out.copy_(n)
    apply_rotary_emb_triton(out[..., -2 * RP:], freqs, positions=pos)

o1 = torch.empty_like(q)
o2 = torch.empty_like(q)
ref(q, o1)
q_norm_rope_fused(q, o2, eps, freqs, pos, H)
torch.musa.synchronize()
print("identical:", bool((o1 == o2).all()), "diff:", int((o1 != o2).sum()), "of", o1.numel())

def bench(name, fn, n=50):
    for _ in range(5): fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(n): fn()
    torch.musa.synchronize()
    print(f"{name:14s} {(time.perf_counter()-t0)/n*1000:7.3f} ms")

bench("ref_q", lambda: ref(q, o1))
bench("fused_q", lambda: q_norm_rope_fused(q, o2, eps, freqs, pos, H))
