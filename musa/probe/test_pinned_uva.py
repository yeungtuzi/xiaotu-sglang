"""验证 MUSA UVA：Triton kernel 能否直接读 pinned 主机内存。"""
import torch
import triton
import triton.language as tl

dev = "musa"


@triton.jit
def _read_host(HOST_PTR, OUT, N: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    v = tl.load(HOST_PTR + offs, mask=mask, other=0.0)
    tl.store(OUT + offs, v + 1.0, mask=mask)


N = 4096
host = torch.arange(N, dtype=torch.float32).pin_memory()
print("is_pinned:", host.is_pinned(), flush=True)
out = torch.zeros(N, device=dev, dtype=torch.float32)
try:
    _read_host[(triton.cdiv(N, 1024),)](host, out, N, BLOCK=1024)
    torch.musa.synchronize()
    ok = torch.allclose(out.cpu(), host + 1.0)
    print(f"UVA direct host read: OK={ok} first={float(out[0]):.1f}", flush=True)
except Exception as e:
    print(f"UVA direct host read FAILED: {type(e).__name__}: {str(e)[:90]}", flush=True)

# 备选：pin_memory + to(device) 的 H2D（普通拷贝）
try:
    d = host.to(dev, non_blocking=True)
    torch.musa.synchronize()
    print(f"pinned H2D copy ok max_err={(d.cpu()-host).abs().max().item():.3f}", flush=True)
except Exception as e:
    print(f"pinned H2D FAILED: {type(e).__name__}: {str(e)[:90]}", flush=True)
