"""逐项隔离：捕获体内单独放 分配 / mm / Triton / elementwise，看谁不 capture-safe。"""
import torchada  # 必须先导入：把 torch.cuda.CUDAGraph 映射到 MUSAGraph
import torch, triton, triton.language as tl
d = "musa:0"
w = torch.randn(2560, 2560, device=d, dtype=torch.bfloat16)
x = torch.randn(1, 2560, device=d, dtype=torch.bfloat16)
big = torch.empty(64 * 1024 * 1024, device=d, dtype=torch.uint8)   # 预分配 arena

@triton.jit
def _k(a_ptr, o_ptr, N: tl.constexpr, BN: tl.constexpr):
    off = tl.arange(0, BN)
    tl.store(o_ptr + off, tl.load(a_ptr + off) * 2.0)

o_t = torch.empty(2560, device=d, dtype=torch.bfloat16)

cases = {
    "纯分配 torch.empty(4)": lambda: torch.empty(4, device=d),
    "纯分配 4MB": lambda: torch.empty(1024 * 1024, device=d),
    "torch.mm bf16": lambda: torch.mm(x, w),
    "torch elementwise mul": lambda: x * 2.0,
    "triton 内核（预分配 out）": lambda: _k[(1,)](x, o_t, 2560, 4096),
    "triton 内核（内部 torch.empty）": lambda: _k[(1,)](x, torch.empty(2560, device=d, dtype=torch.bfloat16), 2560, 4096),
    "rms_norm (MUDNN)": lambda: torch.nn.functional.rms_norm(x, (2560,), None, 1e-5),
}
for name, fn in cases.items():
    try:
        fn(); torch.musa.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        torch.musa.synchronize(); g.replay(); torch.musa.synchronize()
        print(f"OK    {name}", flush=True)
    except Exception as e:
        msg = str(e).splitlines()[0][:90]
        print(f"FAIL  {name}: {type(e).__name__} {msg}", flush=True)
