"""证明：MUSA 上图捕获可行 —— 只要被捕获区域**不分配内存**（全部 out= 预分配）。
模拟 48 层 decode：mm(out=) + 逐元素(out=) + Triton 内核(out=)，对比 eager 与 replay。"""
import time, torch, triton, triton.language as tl
d = "musa:0"

@triton.jit
def silu_mul(a_ptr, b_ptr, o_ptr, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    x = tl.load(a_ptr + i, mask=m, other=0.0)
    y = tl.load(b_ptr + i, mask=m, other=0.0)
    tl.store(o_ptr + i, (x * 1.5) + y, mask=m)

H, I, LAYERS, BLOCK = 2560, 640, 48, 256
x = torch.randn(1, H, device=d, dtype=torch.bfloat16)
w13 = torch.randn(H, 2 * I, device=d, dtype=torch.bfloat16)
w2 = torch.randn(I, H, device=d, dtype=torch.bfloat16)
h = torch.empty(1, 2 * I, device=d, dtype=torch.bfloat16)
g = torch.empty(1, I, device=d, dtype=torch.bfloat16)
u = torch.empty(1, I, device=d, dtype=torch.bfloat16)
act = torch.empty(1, I, device=d, dtype=torch.bfloat16)
o = torch.empty(1, H, device=d, dtype=torch.bfloat16)
tmp = torch.empty(1, H, device=d, dtype=torch.bfloat16)
grid = (triton.cdiv(I, BLOCK),)

def step():
    for _ in range(LAYERS):
        torch.mm(x, w13, out=h)          # 无分配（out=）
        g.copy_(h[:, 0::2])              # 无分配（copy_）
        u.copy_(h[:, 1::2])
        silu_mul[grid](g, u, act, I, BLOCK)   # Triton，无分配
        torch.mm(act, w2, out=o)
        tmp.copy_(o)
    return o

# eager 计时
step(); torch.musa.synchronize()
t0 = time.perf_counter()
for _ in range(20): step()
torch.musa.synchronize()
eager_ms = (time.perf_counter() - t0) / 20 * 1e3

# 捕获 + replay
try:
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        step()
    torch.musa.synchronize()
    graph.replay(); torch.musa.synchronize()
    ref = o.clone()
    graph.replay(); torch.musa.synchronize()
    same = torch.allclose(ref, o, atol=1e-2)
    t0 = time.perf_counter()
    for _ in range(20): graph.replay()
    torch.musa.synchronize()
    replay_ms = (time.perf_counter() - t0) / 20 * 1e3
    print(f"✅ 无分配捕获成功：eager {eager_ms:.2f} ms/步  graph replay {replay_ms:.2f} ms/步 "
          f"⇒ {eager_ms/replay_ms:.2f}×  重放结果一致={same}", flush=True)
except Exception as e:
    print(f"❌ 捕获失败：{type(e).__name__} {str(e)[:120]}", flush=True)
