"""MUSA 主机发射成本：Triton 空内核 vs torch 小算子 vs bf16 GEMV（异步入队，不 sync）。"""
import time, torch, triton, triton.language as tl
d = "musa:0"

@triton.jit
def _noop(x_ptr):
    pass

x = torch.zeros(8, device=d)
w = torch.randn(2560, 2560, device=d, dtype=torch.bfloat16)
v = torch.randn(1, 2560, device=d, dtype=torch.bfloat16)

def enqueue_cost(name, fn, n=5000):
    fn(); torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(n): fn()
    t_queue = (time.perf_counter() - t0) / n * 1e6
    torch.musa.synchronize()
    t_total = (time.perf_counter() - t0) / n * 1e6
    print(f"{name}: 入队 {t_queue:6.2f} us/次，含执行 {t_total:6.2f} us/次", flush=True)

enqueue_cost("triton 空内核", lambda: _noop[(1,)](x))
enqueue_cost("torch add_ (8 元素)", lambda: x.add_(0.0))
enqueue_cost("torch mm [1,2560]x[2560,2560] bf16", lambda: torch.mm(v, w), n=200)
enqueue_cost("torch rms_norm 小张量", lambda: torch.nn.functional.rms_norm(v, (2560,), None, 1e-5), n=2000)
