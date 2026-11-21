"""用 torchada 映射的 torch.cuda.CUDAGraph 验证：捕获体内含分配是否可行（此前用 torch.musa.graph 失败）。"""
import torch
print("torch", torch.__version__, "| musa avail", torch.musa.is_available(), flush=True)
try:
    import torchada; print("torchada", getattr(torchada, "__version__", "?"), flush=True)
except Exception as e:
    print("torchada import fail", e, flush=True)
d = "musa:0"
w = torch.randn(2560, 2560, device=d, dtype=torch.bfloat16)
x = torch.randn(1, 2560, device=d, dtype=torch.bfloat16)

def body():
    # 故意包含分配：模拟框架内核的中间张量
    h = torch.nn.functional.rms_norm(x, (2560,), None, 1e-5)
    tmp = torch.empty(4, device=d)                  # 纯分配
    y = torch.mm(h, w)
    return y + tmp.sum() * 0

for api in ("torch.cuda.CUDAGraph", "torch.musa.CUDAGraph"):
    try:
        G = eval(api)()
        gc = torch.cuda.graph if api.startswith("torch.cuda") else torch.musa.graph
        for _ in range(3): body()
        torch.musa.synchronize()
        with gc(G):
            for _ in range(1): out = body()
        torch.musa.synchronize()
        G.replay(); torch.musa.synchronize()
        print(f"{api}: 含分配捕获 OK", flush=True)
    except Exception as e:
        print(f"{api}: FAIL {type(e).__name__} {str(e)[:120]}", flush=True)
