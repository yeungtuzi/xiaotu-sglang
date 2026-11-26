"""诊断：把 fused_k_norm_rope_store_musa 拆成段，量每段 GPU 时间（T=1/8）。"""
import os, time, torch, sys
sys.path.insert(0, "/h/sglang-qsa/python")
from sglang.kernels.ops.attention.dsv4.rope import apply_rotary_emb_triton
from sglang.kernels.ops.kvcache.qfnmx_store_v4 import store_v4

dev = "musa"
torch.manual_seed(0)
T = int(os.environ.get("T", "1"))
D, RD = 512, 64
kv = torch.randn(T, D, dtype=torch.bfloat16, device=dev)
w = torch.randn(D, dtype=torch.bfloat16, device=dev).abs() * 0.5 + 0.5
eps = 1e-6
freqs = torch.randn(T, RD // 2, dtype=torch.complex64, device=dev)
pos = torch.arange(T, dtype=torch.int64, device=dev)
page = 256
nblk = 64
kvc = torch.zeros(nblk, page * 584, dtype=torch.uint8, device=dev)
loc = (torch.arange(T, dtype=torch.int32, device=dev) * 7) % (nblk * page)

def t(name, fn, n=50):
    for _ in range(5): fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(n): fn()
    torch.musa.synchronize()
    print(f"{name:28s} {(time.perf_counter()-t0)/n*1000:8.3f} ms")

def norm_only():
    v = kv.to(torch.float32)
    var = v.pow(2).mean(dim=-1, keepdim=True)
    normed = (v * torch.rsqrt(var + eps)).to(kv.dtype)
    return normed * w.to(normed.dtype)

def norm_rope():
    n = norm_only()
    apply_rotary_emb_triton(n[..., -RD:], freqs, positions=pos)
    return n

def full():
    n = norm_rope()
    store_v4(n, kvc, loc, page)

t("norm_only", norm_only)
t("norm+rope", norm_rope)
t("norm+rope+store", full)
t("store_only", lambda: store_v4(kv, kvc, loc, page))
t("torch_mul", lambda: kv * w.to(kv.dtype))
