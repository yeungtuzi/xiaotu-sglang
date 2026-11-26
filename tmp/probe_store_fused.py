"""验证：用 1 个 Triton kernel 替换 store_v4 的 7 次 launch（正确性 + 计时）。"""
import os, time, torch, sys
sys.path.insert(0, "/h/sglang-qsa/python")
import triton
import triton.language as tl
from sglang.kernels.ops.kvcache.qfnmx_store_v4 import store_v4, NOPE_DIM, ROPE_DIM, TOKEN_BYTES, SCALE_DIM

@triton.jit
def _scatter(q_ptr, rope_ptr, sc_ptr, flat_ptr, dbase_ptr, sbase_ptr,
             NOPE: tl.constexpr, ROPE_B: tl.constexpr, SC: tl.constexpr,
             BLOCK_N: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_S: tl.constexpr):
    t = tl.program_id(0)
    off = tl.program_id(0).to(tl.int64)
    db = tl.load(dbase_ptr + off).to(tl.int64)
    sb = tl.load(sbase_ptr + off).to(tl.int64)
    bn = tl.arange(0, BLOCK_N)
    m = bn < NOPE
    q = tl.load(q_ptr + off * NOPE + bn, mask=m, other=0)
    tl.store(flat_ptr + db + bn, q, mask=m)
    br = tl.arange(0, BLOCK_R)
    r = tl.load(rope_ptr + off * ROPE_B + br)
    tl.store(flat_ptr + db + NOPE + br, r)
    bs = tl.arange(0, BLOCK_S)
    ms = bs < SC
    sv = tl.load(sc_ptr + off * SC + bs, mask=ms, other=0)
    tl.store(flat_ptr + sb + bs, sv, mask=ms)


def store_fused(q_bytes, rope, scale_bytes, cache, data_base, s_base, T):
    rope_bytes = rope.view(torch.uint8).view(T, ROPE_DIM * 2)
    sc8 = torch.cat([scale_bytes, torch.full((T, 1), 127, dtype=torch.uint8, device=cache.device)], dim=1)
    flat = cache.reshape(-1)
    _scatter[(T,)](q_bytes, rope_bytes, sc8, flat, data_base, s_base,
                   NOPE=NOPE_DIM, ROPE_B=ROPE_DIM * 2, SC=SCALE_DIM,
                   BLOCK_N=512, BLOCK_R=ROPE_DIM * 2, BLOCK_S=SCALE_DIM, num_warps=1)


dev = "musa"
torch.manual_seed(0)
T = int(os.environ.get("T", "1"))
page = 256
nblk = 8
nope = torch.randn(T, NOPE_DIM, dtype=torch.float32, device=dev)
blocks = nope.view(T, NOPE_DIM // 64, 64)
amax = blocks.abs().amax(dim=-1)
exp = torch.where(amax > 0, torch.ceil(torch.log2(amax / 448.0)), torch.full_like(amax, -127.0)).clamp(-127, 127)
q = (blocks / torch.exp2(exp).unsqueeze(-1)).clamp(-448, 448).to(torch.float8_e4m3fn)
q_bytes = q.view(torch.uint8).view(T, NOPE_DIM).contiguous()
scale_bytes = (exp + 127).to(torch.uint8)
rope = torch.randn(T, ROPE_DIM, dtype=torch.bfloat16, device=dev)

def bases(cache, loc, layout="legacy"):
    idx = loc.to(torch.int64)
    bi, pos = idx // page, idx % page
    bb = bi * cache.stride(0)
    db = bb + pos * TOKEN_BYTES
    sb = (bb + page * TOKEN_BYTES + pos * SCALE_DIM) if layout == "block" else (db + TOKEN_BYTES)
    return db, sb

loc = torch.arange(T, dtype=torch.int32, device=dev) * 3
c1 = torch.zeros(nblk, page * 584, dtype=torch.uint8, device=dev)
c2 = torch.zeros_like(c1)
db, sb = bases(c1, loc)
store_v4(rope.new_zeros(0) if False else torch.cat([nope.to(torch.bfloat16), rope], dim=1), c1, loc, page)
store_fused(q_bytes, rope, scale_bytes, c2, db, sb, T)
torch.musa.synchronize()
same = bool((c1 == c2).all())
print("bytes identical:", same, "diff:", int((c1 != c2).sum()))

def bench(name, fn, n=50):
    for _ in range(5): fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(n): fn()
    torch.musa.synchronize()
    print(f"{name:22s} {(time.perf_counter()-t0)/n*1000:8.3f} ms")

src = torch.cat([nope.to(torch.bfloat16), rope], dim=1)
bench("store_v4", lambda: store_v4(src, c1, loc, page))
bench("store_fused", lambda: store_fused(q_bytes, rope, scale_bytes, c2, db, sb, T))
