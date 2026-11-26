"""全融合 K 侧：norm(weight) + RoPE(末 64 维) + fp8 量化 + 写分页 cache，1 个 kernel。
与「torch norm+rope → store_v4」逐字节对比。"""
import os, sys, time, torch, triton
import triton.language as tl
sys.path.insert(0, "/h/sglang-qsa/python")
from sglang.kernels.ops.kvcache.qfnmx_store_v4 import store_v4, TOKEN_BYTES, SCALE_DIM, NOPE_DIM, ROPE_DIM, GROUP, FP8_MAX
FP8_MAX_C = tl.constexpr(448.0)

@triton.jit
def _kfused(kv_ptr, w_ptr, freq_ptr, pos_ptr, flat_ptr, dbase_ptr, sbase_ptr,
            eps, D: tl.constexpr, NP: tl.constexpr, RP: tl.constexpr,
            NOPE: tl.constexpr, TOKEN_BYTES_C: tl.constexpr, SC: tl.constexpr,
            GROUP_C: tl.constexpr, FMAX: tl.constexpr):
    t = tl.program_id(0)
    off = t.to(tl.int64)
    # ---- load row + weight
    d = tl.arange(0, D)
    x = tl.load(kv_ptr + off * D + d).to(tl.float32)
    w = tl.load(w_ptr + d).to(tl.float32)
    var = tl.sum(x * x, axis=0) / D
    rs = 1.0 / tl.sqrt(var + eps)
    nrm = (x * rs).to(tl.bfloat16).to(tl.float32) * w
    # ---- rope on last RP dims
    p = tl.arange(0, RP)
    pos = tl.load(pos_ptr + off)
    fr = tl.load(freq_ptr + pos.to(tl.int64) * (2 * RP) + p * 2)
    fi = tl.load(freq_ptr + pos.to(tl.int64) * (2 * RP) + p * 2 + 1)
    xr = tl.load(kv_ptr + off * D + (D - 2 * RP) + p * 2).to(tl.float32)
    xi = tl.load(kv_ptr + off * D + (D - 2 * RP) + p * 2 + 1).to(tl.float32)
    # normed values at rope positions
    wr = tl.load(w_ptr + (D - 2 * RP) + p * 2).to(tl.float32)
    wi = tl.load(w_ptr + (D - 2 * RP) + p * 2 + 1).to(tl.float32)
    nr = (xr * rs).to(tl.bfloat16).to(tl.float32) * wr
    ni = (xi * rs).to(tl.bfloat16).to(tl.float32) * wi
    orr = nr * fr - ni * fi
    oi = nr * fi + ni * fr
    # ---- norms for nope part
    b = tl.arange(0, 512)
    # ---- group scales (7 groups of 64)
    g = tl.arange(0, 8)
    gg = g[:, None] * GROUP_C + tl.arange(0, GROUP_C)[None, :]
    vals = tl.load(kv_ptr + off * D + gg, mask=gg < NOPE, other=0.0).to(tl.float32)
    wg = tl.load(w_ptr + gg, mask=gg < NOPE, other=0.0).to(tl.float32)
    ng = (vals * rs).to(tl.bfloat16).to(tl.float32) * wg
    amax = tl.max(tl.where(gg < NOPE, tl.abs(ng), 0.0), axis=1)
    ex = tl.ceil(tl.log2(tl.maximum(amax, 1e-30) / FMAX))
    ex = tl.where(amax > 0, ex, -127.0)
    ex = tl.minimum(tl.maximum(ex, -127.0), 127.0)
    scale = tl.exp2(ex)
    sc = scale[:, None]
    q = tl.minimum(tl.maximum(ng / sc, -FMAX), FMAX).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    db = tl.load(dbase_ptr + off).to(tl.int64)
    sb = tl.load(sbase_ptr + off).to(tl.int64)
    tl.store(flat_ptr + db + gg, q, mask=gg < NOPE)
    # rope bytes: normed rope part cast to bf16
    ur = orr.to(tl.bfloat16).to(tl.uint16, bitcast=True)
    ui = oi.to(tl.bfloat16).to(tl.uint16, bitcast=True)
    rp = tl.arange(0, RP)
    tl.store(flat_ptr + db + NOPE + rp * 4, (ur & 0xFF).to(tl.uint8))
    tl.store(flat_ptr + db + NOPE + rp * 4 + 1, (ur >> 8).to(tl.uint8))
    tl.store(flat_ptr + db + NOPE + rp * 4 + 2, (ui & 0xFF).to(tl.uint8))
    tl.store(flat_ptr + db + NOPE + rp * 4 + 3, (ui >> 8).to(tl.uint8))
    # scales: 7 bytes + pad 127
    sb8 = tl.arange(0, SC)
    sbytes = (ex + 127.0).to(tl.uint8)
    sbytes = tl.where(sb8 < 7, sbytes, 127).to(tl.uint8)
    tl.store(flat_ptr + sb + sb8, sbytes)


dev = "musa"
torch.manual_seed(0)
T = int(os.environ.get("T", "1"))
page, nblk = 256, 16
kv = torch.randn(T, 512, dtype=torch.bfloat16, device=dev)
w = (torch.randn(512, device=dev).abs() * 0.2 + 0.9).to(torch.bfloat16)
eps = 1e-6
freqs = torch.randn(T, 32, dtype=torch.complex64, device=dev)
pos = torch.arange(T, dtype=torch.int64, device=dev)
loc = (torch.arange(T, dtype=torch.int32, device=dev) * 5) % (nblk * page)

# reference
v = kv.to(torch.float32)
var = v.pow(2).mean(dim=-1, keepdim=True)
normed = (v * torch.rsqrt(var + eps)).to(kv.dtype) * w.to(kv.dtype)
from sglang.kernels.ops.attention.dsv4.rope import apply_rotary_emb_triton
apply_rotary_emb_triton(normed[..., -64:], freqs, positions=pos)
c1 = torch.zeros(nblk, page * 584, dtype=torch.uint8, device=dev)
c2 = torch.zeros_like(c1)
store_v4(normed, c1, loc, page)
idx = loc.to(torch.int64); bb = (idx // page) * c1.stride(0); ps = idx % page
db = bb + ps * TOKEN_BYTES; sb = db + TOKEN_BYTES
_kfused[(T,)](kv, w, torch.view_as_real(freqs).flatten(-2), pos, c2.reshape(-1), db, sb,
               eps, D=512, NP=32, RP=32, NOPE=NOPE_DIM, TOKEN_BYTES_C=TOKEN_BYTES,
               SC=SCALE_DIM, GROUP_C=GROUP, FMAX=448.0, num_warps=1)
torch.musa.synchronize()
d = (c1 != c2)
print("identical:", bool((~d).all()), "diff bytes:", int(d.sum()))
blocks = torch.nonzero(d.any(dim=1)).flatten().tolist()
for bi in blocks[:2]:
    row = d[bi]
    idxs = torch.nonzero(row).flatten().tolist()
    print(f"block {bi}: {len(idxs)} diff, first={idxs[:10]}")
    for o in idxs[:3]:
        print(f"  off {o} ref={c1[bi, o].item()} new={c2[bi, o].item()}")
    print("  nope_diffs", sum(1 for o in idxs if o < 448), "rope", sum(1 for o in idxs if 448 <= o < 576), "scale", sum(1 for o in idxs if 576 <= o < 584))

def bench(name, fn, n=50):
    for _ in range(5): fn()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(n): fn()
    torch.musa.synchronize()
    print(f"{name:12s} {(time.perf_counter()-t0)/n*1000:7.3f} ms")

bench("ref_chain", lambda: store_v4(normed, c1, loc, page))
bench("kfused", lambda: _kfused[(T,)](kv, w, torch.view_as_real(freqs).flatten(-2), pos, c2.reshape(-1), db, sb,
               eps, D=512, NP=32, RP=32, NOPE=NOPE_DIM, TOKEN_BYTES_C=TOKEN_BYTES,
               SC=SCALE_DIM, GROUP_C=GROUP, FMAX=448.0, num_warps=1))
