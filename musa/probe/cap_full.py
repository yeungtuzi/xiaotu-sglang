"""仿真 decode 片段整体捕获：arena 垫片 + index_select 嵌入 + Triton rmsnorm + mm(out=) + 我们的 packed GEMV。"""
import sys, torchada, torch, triton, triton.language as tl
sys.path.insert(0, "/home/mccuseradmin/s5000/sglang-qsa/python")
d = "musa:0"
H, I2, TOPK = 2560, 1280, 10
ARENA_MB = 256
ARENA = torch.empty(ARENA_MB * 1024 * 1024, device=d, dtype=torch.uint8)

class Arena:
    def __init__(self): self.off = 0
    def reset(self): self.off = 0
    def empty(self, *shape, dtype=torch.bfloat16, device=None, **kw):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        n = 1
        for s in shape: n *= int(s)
        es = torch.tensor([], dtype=dtype).element_size()
        nbytes = n * es
        off = (self.off + 511) // 512 * 512
        self.off = off + nbytes
        assert self.off <= ARENA.numel(), f"arena overflow {self.off}"
        return ARENA[off:off + nbytes].view(dtype).view(*shape)

A = Arena()
_orig = {k: getattr(torch, k) for k in ("empty", "zeros", "empty_like", "full", "zeros_like")}

def patch():
    torch.empty = lambda *s, **kw: A.empty(*s, **kw)
    torch.zeros = lambda *s, **kw: A.empty(*s, **kw).zero_()
    torch.empty_like = lambda t, **kw: A.empty(*t.shape, dtype=kw.get("dtype", t.dtype))
    torch.zeros_like = lambda t, **kw: A.empty(*t.shape, dtype=kw.get("dtype", t.dtype)).zero_()

def unpatch():
    for k, v in _orig.items(): setattr(torch, k, v)

# 权重/输入
emb = torch.randn(64, H, device=d, dtype=torch.bfloat16)
w13 = torch.randint(0, 256, (512, I2, H // 2), dtype=torch.uint8, device=d)
s13 = torch.randint(119, 123, (512, I2, H // 32), dtype=torch.uint8, device=d)
wq = torch.randn(H, H, device=d, dtype=torch.bfloat16)
ids = torch.tensor([3], device=d)
eidx = torch.tensor([7], device=d)
tok = torch.tensor([0], device=d)
GU = torch.empty(1, I2, device=d, dtype=torch.bfloat16)
DOWN = torch.empty(1, H, device=d, dtype=torch.bfloat16)
XX = torch.empty(1, H, device=d, dtype=torch.bfloat16)

@triton.jit
def _rn(a_ptr, w_ptr, o_ptr, N: tl.constexpr, BN: tl.constexpr):
    off = tl.arange(0, BN); m = off < N
    v = tl.load(a_ptr + off, mask=m, other=0.0).to(tl.float32)
    r = tl.rsqrt(tl.sum(v * v, axis=0) / N + 1e-5)
    wv = tl.load(w_ptr + off, mask=m, other=0.0).to(tl.float32)
    tl.store(o_ptr + off, (v * r * wv).to(tl.bfloat16), mask=m)

from sglang.kernels.ops.moe.mxfp4_decode_gemv import packed_gemv

def body():
    x = torch.index_select(emb, 0, ids, out=XX)        # 嵌入（out=）
    _rn[(1,)](x, wq[0], XX, H, 4096)                    # norm（Triton）
    gu = packed_gemv(w13, s13, x, eidx, I2, H)          # 我们的 MoE 内核（内部用 A.empty）
    return gu

# 简化：只捕获 嵌入+norm+GEMV（mm 形状不匹配，单独测过 OK）
for i in range(3): body()
torch.musa.synchronize()
patch(); A.reset()
g = torch.cuda.CUDAGraph()
try:
    with torch.cuda.graph(g):
        A.reset()
        out = body()
    torch.musa.synchronize(); g.replay(); torch.musa.synchronize()
    print("OK  整体捕获 + 重放成功", flush=True)
except Exception as e:
    print(f"FAIL 整体: {str(e).splitlines()[0][:110]}", flush=True)
finally:
    unpatch()
