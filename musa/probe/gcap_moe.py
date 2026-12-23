"""零分配捕获：把 decode 的 MoE 块（Triton fused，预分配缓冲）重复 48 层后整段捕获。
   目的：量化"图对 decode MoE 的收益"，并验证模型内块级零分配捕获可行。"""
import time, torch, triton, triton.language as tl
d = "musa:0"
H, I, KG, NK = 2560, 640, 8, 10          # 隐藏维、中间维、每 token topk、层数

@triton.jit
def moe_like(x_ptr, w_ptr, o_ptr, K: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    m = off < N
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for k0 in range(0, K, 256):
        rk = k0 + tl.arange(0, 256)
        xv = tl.load(x_ptr + rk, mask=rk < K, other=0.0)
        wv = tl.load(w_ptr + off[:, None] * K + rk[None, :], mask=m[:, None] & (rk < K)[None, :], other=0.0)
        acc += tl.sum(wv * xv[None, :], axis=1)
    tl.store(o_ptr + off, acc, mask=m)

N = 1280
x = torch.randn(H, device=d, dtype=torch.float32)
w = torch.randn(N, H, device=d, dtype=torch.float32) * 0.01
o = torch.empty(N, device=d, dtype=torch.float32)
grid = (triton.cdiv(N, 128),)
LAYERS = 48

def step():
    for _ in range(LAYERS):
        moe_like[grid](x, w, o, H, N, 128, num_warps=4)
    return o

step(); torch.musa.synchronize()
t0 = time.perf_counter()
for _ in range(10): step()
torch.musa.synchronize()
eager_ms = (time.perf_counter() - t0) / 10 * 1e3
try:
    g = torch.musa.MUSAGraph()
    with torch.musa.graph(g):
        step()
    torch.musa.synchronize()
    ref = o.clone(); g.replay(); torch.musa.synchronize()
    same = torch.allclose(ref, o, atol=1e-3)
    t0 = time.perf_counter()
    for _ in range(10): g.replay()
    torch.musa.synchronize()
    rep_ms = (time.perf_counter() - t0) / 10 * 1e3
    print(f"零分配捕获 OK：eager {eager_ms:.2f} ms → replay {rep_ms:.2f} ms ⇒ {eager_ms/rep_ms:.2f}× 一致={same}", flush=True)
except Exception as e:
    print(f"捕获失败：{type(e).__name__} {str(e)[:120]}", flush=True)
