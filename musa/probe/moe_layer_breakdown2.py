"""ds41f encoder 层 MoE 逐段设备耗时（v2：每段独立同步、warmup、多次取最小）。

与 v1 的区别：v1 不做同步，host 计时被队列背压污染（bmm 610 ms 而实测 device 14 ms）。
v2 对每段单独 sync 计时，能真正回答「一层 225 ms 花在哪」。

同时给出三个候选改进的量级：
  A 单次 index_add_（代替 384 次逐专家散播）
  B 更宽的 fp4→fp8 LUT 展开内核（uint32 一次 4 个 nibble → 8 个 fp8）
  C 路由排序用 int32（对照 int64 的 MUSA 排序实现）
"""
import time

import torch
import triton
import triton.language as tl

H = 5120
I = 2304
E = 384
TOPK = 6
T = 8192
CAP = 512
BMM_N = 64
SLOTS = T * TOPK
dev = "musa:0"

_KOFF = 16
_NIB = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def fp8_lut(device):
    nib = torch.tensor(_NIB, dtype=torch.float32)
    rows = []
    for ki in range(33):
        vals = nib * (2.0 ** (ki - _KOFF))
        f8 = vals.to(torch.float8_e4m3fn).view(torch.uint8).to(torch.int64)
        b = torch.arange(256, dtype=torch.int64)
        rows.append((f8[(b >> 4) & 0xF] << 8) | f8[b & 0xF])
    return torch.stack(rows).to(torch.int32).to(device)


# ---- 现有内核：每元素一个 uint8 → 一个 uint16
@triton.jit
def _expand_v1(p_ptr, s_ptr, lut_ptr, o16_ptr, K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    kb = tl.program_id(1)
    HB: tl.constexpr = K // 2
    off = kb * BLOCK + tl.arange(0, BLOCK)
    m = off < HB
    b = tl.load(p_ptr + row * HB + off, mask=m, other=0).to(tl.int32)
    sc = tl.load(s_ptr + row * (K // 32) + (off // 16), mask=m, other=127).to(tl.int32)
    ki = tl.minimum(tl.maximum(sc - 127 + 16, 0), 32)
    v = tl.load(lut_ptr + ki * 256 + b)
    tl.store(o16_ptr + row * HB + off, v.to(tl.uint16), mask=m)


# ---- 新内核：一次读 uint32（4 个 nibble = 4 个 fp8 = 8 字节写），BLOCK 行内连续
@triton.jit
def _expand_v4(p_ptr, s_ptr, lut_ptr, o32_ptr, K: tl.constexpr, BLOCK: tl.constexpr):
    """p: [rows, K/8] uint32（= K/2 字节），s: [rows, K/32] uint8，o: [rows, K/4] uint32。"""
    row = tl.program_id(0)
    kb = tl.program_id(1)
    KB: tl.constexpr = K // 8
    off = kb * BLOCK + tl.arange(0, BLOCK)
    m = off < KB
    w32 = tl.load(p_ptr + row * KB + off, mask=m, other=0).to(tl.uint32)
    # 该 uint32 覆盖的 4 个字节 ⇒ 8 个 nibble ⇒ 8 个 fp8 = 2 个 uint32 输出
    # 每个 nibble 的 scale 组号：nibble 序号 = off*8 + i，scale 序号 = (off*8+i)//32 = off//4
    si = tl.load(s_ptr + row * (K // 32) + (off // 4), mask=m, other=127).to(tl.int32)
    ki = tl.minimum(tl.maximum(si - 127 + 16, 0), 32) * 256
    b0 = w32 & 0xFF
    b1 = (w32 >> 8) & 0xFF
    b2 = (w32 >> 16) & 0xFF
    b3 = (w32 >> 24) & 0xFF
    v0 = tl.load(lut_ptr + ki + b0)
    v1 = tl.load(lut_ptr + ki + b1)
    v2 = tl.load(lut_ptr + ki + b2)
    v3 = tl.load(lut_ptr + ki + b3)
    # v = (f8_hi << 8) | f8_lo（小端：低半在前）；两两打包成 uint32 再写
    w0 = v0 | (v1 << 16)
    w1 = v2 | (v3 << 16)
    tl.store(o32_ptr + row * (K // 4) + off * 2, w0, mask=m)
    tl.store(o32_ptr + row * (K // 4) + off * 2 + 1, w1, mask=m)


def expand_v1(packed, scales, lut, block=1024):
    e, n, kh = packed.shape
    k = kh * 2
    out = torch.empty((e, n, k), dtype=torch.uint8, device=packed.device)
    rows = e * n
    _expand_v1[(rows, triton.cdiv(k // 2, block))](
        packed.reshape(rows, kh), scales.reshape(rows, k // 32), lut,
        out.view(torch.uint16).reshape(rows, k // 2), k, block, num_warps=8)
    return out.view(torch.float8_e4m3fn)


def expand_v4(packed, scales, lut, block=512):
    e, n, kh = packed.shape
    k = kh * 2
    out = torch.empty((e, n, k), dtype=torch.uint8, device=packed.device)
    rows = e * n
    _expand_v4[(rows, triton.cdiv(k // 8, block))](
        packed.reshape(rows, kh).view(torch.int32).reshape(rows, kh // 4),
        scales.reshape(rows, k // 32), lut,
        out.view(torch.int32).reshape(rows, k // 4), k, block, num_warps=4)
    return out.view(torch.float8_e4m3fn)


def quant_rows(x):
    s = (x.abs().amax(dim=-1, keepdim=True) / 448.0).clamp_min(1e-6)
    return (x / s).to(torch.float8_e4m3fn), s.squeeze(-1)


def bmm_fp8(a, b, m, n):
    out = torch.empty((a.shape[0], m, n), dtype=torch.bfloat16, device=a.device)
    return torch.bmm(a, b, out=out)


def bench(fn, reps=5, warm=2):
    for _ in range(warm):
        fn()
    torch.musa.synchronize()
    best = 1e9
    tot = 0.0
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        torch.musa.synchronize()
        dt = (time.perf_counter() - t0) * 1e3
        best = min(best, dt)
        tot += dt
    return best, tot / reps


print(f"[cfg] T={T} H={H} I={I} E={E} topk={TOPK} bmm_n={BMM_N}", flush=True)

g = torch.Generator(device="cpu").manual_seed(0)
ids = torch.randint(0, E, (T, TOPK), generator=g).to(dev)
wts = torch.rand((T, TOPK), generator=g).to(dev)
flat_ids = ids.reshape(-1)
flat_w = wts.reshape(-1).to(torch.float32)
lut = fp8_lut(dev)
w13p = torch.randint(0, 256, (BMM_N, 2 * I, H // 2), dtype=torch.uint8, generator=g).to(dev)
w13s = torch.full((BMM_N, 2 * I, (H // 2) // 16), 127, dtype=torch.uint8, device=dev)
w2p = torch.randint(0, 256, (BMM_N, H, I // 2), dtype=torch.uint8, generator=g).to(dev)
w2s = torch.full((BMM_N, H, (I // 2) // 16), 127, dtype=torch.uint8, device=dev)
xb = torch.randn(T, H, device=dev, dtype=torch.bfloat16)
torch.musa.synchronize()

# 校验 v4 与 v1 输出一致
o1 = expand_v1(w13p[:2], w13s[:2], lut)
o4 = expand_v4(w13p[:2], w13s[:2], lut)
same = bool((o1.view(torch.uint8) == o4.view(torch.uint8)).all())
print(f"[check] expand_v4 == expand_v1 : {same}", flush=True)

# ---------------------------------------------------------------- 路由
valid = (flat_ids >= 0) & (flat_ids < E)
b_w, _ = bench(lambda: torch.where(valid, flat_ids, torch.full_like(flat_ids, E)))
fids = torch.where(valid, flat_ids, torch.full_like(flat_ids, E))
fids32 = fids.to(torch.int32)
b_s64, _ = bench(lambda: torch.argsort(fids, stable=True))
b_s32, _ = bench(lambda: torch.argsort(fids32, stable=True))
b_bc, _ = bench(lambda: torch.bincount(fids, minlength=E + 1)[:E])
counts = torch.bincount(fids, minlength=E + 1)[:E]
offs = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
counts_l = counts.tolist()
offs_l = offs.tolist()
order = torch.argsort(fids, stable=True)
b_tol, _ = bench(lambda: (counts.tolist(), offs.tolist()))
print(f"[route] where={b_w:.2f} sort_i64={b_s64:.2f} sort_i32={b_s32:.2f} "
      f"bincount={b_bc:.2f} tolist={b_tol:.2f} ms", flush=True)

# ---------------------------------------------------------------- 批次任务
tasks = []
for e in range(E):
    c, o0 = counts_l[e], offs_l[e]
    while c > 0:
        n = min(c, CAP)
        tasks.append((e, o0, n))
        o0 += n
        c -= n
batches = [tasks[b:b + BMM_N] for b in range(0, len(tasks), BMM_N)]
mmax = [max(t[2] for t in b) for b in batches]
print(f"[batches] n={len(batches)} Mmax={mmax} 每批真实行={[sum(t[2] for t in b) for b in batches]}", flush=True)

# idx 预填（真实的 6 批）
idx_all = []
for batch in batches:
    M = max(t[2] for t in batch)
    idx = torch.zeros((len(batch), M), dtype=torch.long, device=dev)
    for j, (e, o0, cj) in enumerate(batch):
        idx[j, :cj] = order[o0:o0 + cj] // TOPK
    idx_all.append(idx)


def fill_idx(batch, M):
    idx = torch.zeros((len(batch), M), dtype=torch.long, device=dev)
    for j, (e, o0, cj) in enumerate(batch):
        idx[j, :cj] = order[o0:o0 + cj] // TOPK
    return idx


b_fill, _ = bench(lambda: [fill_idx(b, max(t[2] for t in b)) for b in batches])
print(f"[idxfill] 6 批合计 = {b_fill:.2f} ms", flush=True)

M0 = mmax[0]
xg0 = xb.index_select(0, idx_all[0].reshape(-1)).view(len(batches[0]), M0, H)
b_gx, _ = bench(lambda: xb.index_select(0, idx_all[0].reshape(-1)).view(len(batches[0]), M0, H))
print(f"[gather_x] 单批 = {b_gx:.2f} ms", flush=True)

sel0 = torch.tensor([e for e, _, _ in batches[0]], dtype=torch.long, device=dev)
b_sel, _ = bench(lambda: torch.tensor([e for e, _, _ in batches[0]], dtype=torch.long, device=dev))
g13s = w13p[:len(batches[0])].index_select(0, sel0)
print(f"[sel] 建 tensor = {b_sel:.2f} ms", flush=True)

# ---------------------------------------------------------------- 展开
e13 = expand_v1(w13p[:BMM_N], w13s[:BMM_N], lut)
e2_ = expand_v1(w2p[:BMM_N], w2s[:BMM_N], lut)
v13 = expand_v4(w13p[:BMM_N], w13s[:BMM_N], lut)
v2_ = expand_v4(w2p[:BMM_N], w2s[:BMM_N], lut)
b_e13_1, _ = bench(lambda: expand_v1(w13p[:BMM_N], w13s[:BMM_N], lut))
b_e2_1, _ = bench(lambda: expand_v1(w2p[:BMM_N], w2s[:BMM_N], lut))
b_e13_4, _ = bench(lambda: expand_v4(w13p[:BMM_N], w13s[:BMM_N], lut))
b_e2_4, _ = bench(lambda: expand_v4(w2p[:BMM_N], w2s[:BMM_N], lut))
nbytes = (w13p[:BMM_N].numel() + w2p[:BMM_N].numel())  # 读字节数
print(f"[expand] v1 w13={b_e13_1:.2f} w2={b_e2_1:.2f} 合计={b_e13_1+b_e2_1:.2f}ms "
      f"({(nbytes*1.5/2**30)/((b_e13_1+b_e2_1)/1e3):.0f} GiB/s 有效)", flush=True)
print(f"[expand] v4 w13={b_e13_4:.2f} w2={b_e2_4:.2f} 合计={b_e13_4+b_e2_4:.2f}ms "
      f"(加速 {(b_e13_1+b_e2_1)/(b_e13_4+b_e2_4):.2f}×)", flush=True)
per = (b_e13_1 + b_e2_1)
print(f"[expand] 一层 6 批折算 v1={(per*6):.1f} ms  v4={((b_e13_4+b_e2_4)*6):.1f} ms", flush=True)

# ---------------------------------------------------------------- GEMM 链（单批）
w13t = v13.transpose(1, 2).contiguous() if False else v13.transpose(1, 2)
w2t = v2_.transpose(1, 2)


def gemm_chain():
    xg8, sx = quant_rows(xg0)
    gu = bmm_fp8(xg8, w13t, M0, 2 * I)
    gu = gu * sx.unsqueeze(-1)
    act = torch.nn.functional.silu(gu[..., :I]) * gu[..., I:]
    act8, sa = quant_rows(act)
    y = bmm_fp8(act8, w2t, M0, H)
    return y * sa.unsqueeze(-1)


b_gemm, _ = bench(gemm_chain)
print(f"[gemm] 单批(gn={len(batches[0])}, M={M0}) 全链 = {b_gemm:.2f} ms ⇒ 6 批 {b_gemm*6:.1f} ms", flush=True)

# 拆细：只 gate_up / 只 down
xg8, sx = quant_rows(xg0)
gu = bmm_fp8(xg8, w13t, M0, 2 * I)
b_g1, _ = bench(lambda: bmm_fp8(xg8, w13t, M0, 2 * I))
act = torch.nn.functional.silu(gu[..., :I]) * gu[..., I:]
act8, sa = quant_rows(act)
b_g2, _ = bench(lambda: bmm_fp8(act8, w2t, M0, H))
b_sw, _ = bench(lambda: torch.nn.functional.silu(gu[..., :I]) * gu[..., I:])
b_q, _ = bench(lambda: quant_rows(xg0))
print(f"[gemm-detail] gate_up={b_g1:.2f} down={b_g2:.2f} swiglu={b_sw:.2f} quant={b_q:.2f} ms", flush=True)

# ---------------------------------------------------------------- 散播
y0 = gemm_chain()
y0 = y0.contiguous()
out32 = torch.zeros(T, H, device=dev, dtype=torch.float32)


def scatter_per_expert():
    for j, (e, o0, cj) in enumerate(batches[0]):
        sel_tok = order[o0:o0 + cj]
        out32.index_add_(0, sel_tok // TOPK, y0[j, :cj].float() * flat_w[sel_tok].unsqueeze(-1))


slots_all = torch.cat([order[o0:o0 + cj] for (e, o0, cj) in batches[0]], 0)
tok_all = slots_all // TOPK
w_all = flat_w[slots_all]
y_rows = torch.cat([y0[j, :cj] for j, (e, o0, cj) in enumerate(batches[0])], 0)


def scatter_merged():
    out32.index_add_(0, tok_all, y_rows.float() * w_all.unsqueeze(-1))


b_sp, _ = bench(scatter_per_expert, reps=3)
b_sm, _ = bench(scatter_merged, reps=3)
print(f"[scatter] 单批 逐专家={b_sp:.2f} ms 合并1次={b_sm:.2f} ms ⇒ 一层 6 批: "
      f"{b_sp*6:.0f} vs {b_sm*6:.0f} ms", flush=True)

# 整层单次散播（49152 槽）
y_all = torch.empty((SLOTS, H), device=dev, dtype=torch.bfloat16)
order_all = torch.argsort(fids, stable=True)
tok_layer = order_all // TOPK
w_layer = flat_w[order_all]
b_sl, _ = bench(lambda: out32.index_add_(0, tok_layer, y_all.float() * w_layer.unsqueeze(-1)), reps=3)
print(f"[scatter] 整层单次(49152 槽) = {b_sl:.2f} ms", flush=True)

# ---------------------------------------------------------------- 单批全链（测量总账）
def one_batch():
    gemm_chain()
    scatter_per_expert()


def one_batch_fast():
    gemm_chain()
    scatter_merged()


b_ob, _ = bench(one_batch, reps=3)
b_obf, _ = bench(one_batch_fast, reps=3)
print(f"[batch] 全链(逐专家散播)={b_ob:.2f} ms  全链(合并散播)={b_obf:.2f} ms", flush=True)
print("[done]", flush=True)
