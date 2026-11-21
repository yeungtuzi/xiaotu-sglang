"""验证：Triton kernel 能否直接读/写对端 GPU 的显存指针（P2P/UVA）。"""
import torch
import triton
import triton.language as tl

dev = "musa"


@triton.jit
def _peer_ar(LOCAL, PEER, OUT, N: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    a = tl.load(LOCAL + offs, mask=mask, other=0.0)
    b = tl.load(PEER + offs, mask=mask, other=0.0)     # 对端显存
    tl.store(OUT + offs, a + b, mask=mask)


N = 2560
torch.musa.set_device(torch.device("musa", 0))
local = torch.randn(N, device="musa:0", dtype=torch.float32)
peer = torch.arange(N, device="musa:1", dtype=torch.float32)
out = torch.zeros(N, device="musa:0", dtype=torch.float32)
print("peer ptr readable?", flush=True)
try:
    _peer_ar[(triton.cdiv(N, 1024),)](local, peer, out, N, BLOCK=1024)
    torch.musa.synchronize()
    ok = torch.allclose(out.cpu(), local.cpu() + peer.cpu())
    print(f"  Triton peer read: OK={ok} sample={float(out[0]):.2f} (expect {float(local[0])+0.0:.2f})", flush=True)
except Exception as e:
    print(f"  FAILED: {type(e).__name__}: {str(e)[:110]}", flush=True)
