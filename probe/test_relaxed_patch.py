"""验证 sitecustomize 补丁生效：默认（不传 mode）捕获期分配应成功。"""
import torchada, torch

x = torch.randn(1024, device="musa"); out = torch.empty_like(x)
pool = torch.musa.graph_pool_handle()
s = torch.musa.Stream(); s.wait_stream(torch.musa.current_stream())
with torch.musa.stream(s):
    for _ in range(3): torch.mul(x, 2.0, out=out)
torch.musa.current_stream().wait_stream(s); torch.musa.synchronize()
g = torch.musa.MUSAGraph()
with torch.musa.graph(g):            # 不传 mode，走默认
    torch.mul(x, 2.0, out=out)
    z = torch.empty(1024, device="musa")
    z.copy_(out)
print("PATCH_DEFAULT_CAPTURE_ALLOC_OK")
