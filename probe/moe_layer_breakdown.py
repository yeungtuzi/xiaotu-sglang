"""ds41f encoder-layer MoE 逐段耗时拆解（GPU2 空载，纯 host 计时 + 一次 event 汇总）。

目的：把「一层 225 ms（J319 记的 ~370 ms 其它）」拆成可归因的几段，全部按真实形状：
  H=5120, I(moe_intermediate)=2304, E=384, topk=6, T=8192 ⇒ 49152 槽位
  w13 fp4 packed [4608, 2560] / 专家 = 11.8 MB，w2 [5120, 1152] = 5.9 MB，合计 17.7 MB
  一层全 384 专家 = 6.8 GB（与 J319 的 124 ms @ 55 GB/s 一致）

被测对象（与 tools/qfnmx_cpu_moe.py 的 bmm 分块路径一一对应）：
  1 route:  where + argsort(stable) + bincount + cumsum + **tolist（隐式同步）**
  2 batch:  idx 填充循环（每专家一次切片赋值） + index_select 收集 xg
  3 wgth:   sel 张量 + g13/g2 index_select
  4 expand: fp4→fp8 LUT 展开（w13、w2）
  5 gemm:   fp8 bmm gate_up + SwiGLU + 行量化 + fp8 bmm down
  6 scatter: 逐专家 index_add_（fp32 out，当前实现） vs 单次 index_add_（合并版）

用法（容器内）：
  MUSA_VISIBLE_DEVICES=2 python3.10 -u /h/probe/moe_layer_breakdown.py
"""
import os
import time

import torch
import triton
import triton.language as tl

H = 5120
I = 2304          # moe_intermediate_size
E = 384
TOPK = 6
T = 8192
CAP = 512         # _bmm_buffers 的 cap
BMM_N = 64        # BMM_CHUNK
SLOTS = T * TOPK

dev = "musa:0"


def now():
    return time.perf_counter()


def ms(t0):
    return (now() - t0) * 1e3


# ---------------------------------------------------------------- LUT 展开内核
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


@triton.jit
def _expand_kernel(p_ptr, s_ptr, lut_ptr, o16_ptr, K: tl.constexpr, BLOCK: tl.constexpr):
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


def expand(packed, scales, lut, block=1024):
    e, n, kh = packed.shape
    k = kh * 2
    out = torch.empty((e, n, k), dtype=torch.uint8, device=packed.device)
    rows = e * n
    _expand_kernel[(rows, triton.cdiv(k // 2, block))](
        packed.reshape(rows, kh), scales.reshape(rows, k // 32), lut,
        out.view(torch.uint16).reshape(rows, k // 2), k, block, num_warps=8)
    return out.view(torch.float8_e4m3fn)


def quant_rows(x):
    s = (x.abs().amax(dim=-1, keepdim=True) / 448.0).clamp_min(1e-6)
    return (x / s).to(torch.float8_e4m3fn), s.squeeze(-1)


def bmm_fp8(a, b, m, n):
    out = torch.empty((a.shape[0], m, n), dtype=torch.bfloat16, device=a.device)
    return torch.bmm(a, b, out=out)


# ---------------------------------------------------------------- 数据准备
print(f"[cfg] T={T} H={H} I={I} E={E} topk={TOPK} bmm_n={BMM_N} cap={CAP}", flush=True)

# 路由分布：均匀随机（真实 encoder 层接近均匀；这里同时报告分布统计）
g = torch.Generator(device="cpu").manual_seed(0)
ids = torch.randint(0, E, (T, TOPK), generator=g).to(dev)
wts = torch.rand((T, TOPK), generator=g).to(dev)

flat_ids = ids.reshape(-1)
flat_w = wts.reshape(-1).to(torch.float32)

lut = fp8_lut(dev)
# 只常驻 64 个专家的 fp4 权重（正是每个 DMA/bmm 批次的工作集）
w13p = torch.randint(0, 256, (BMM_N, 2 * I, H // 2), dtype=torch.uint8, generator=g).to(dev)
w13s = torch.full((BMM_N, 2 * I, (H // 2) // 16), 127, dtype=torch.uint8, device=dev)
w2p = torch.randint(0, 256, (BMM_N, H, I // 2), dtype=torch.uint8, generator=g).to(dev)
w2s = torch.full((BMM_N, H, (I // 2) // 16), 127, dtype=torch.uint8, device=dev)
xb = torch.randn(T, H, device=dev, dtype=torch.bfloat16)
torch.musa.synchronize()
print(f"[mem] 权重常驻 {((w13p.numel()+w2p.numel())/2**30):.2f} GiB(fp4)", flush=True)

# ---------------------------------------------------------------- 1 路由
t0 = now()
valid = (flat_ids >= 0) & (flat_ids < E)
fids = torch.where(valid, flat_ids, torch.full_like(flat_ids, E))
t_where = ms(t0)

t0 = now()
order = torch.argsort(fids, stable=True)
t_sort64 = ms(t0)
torch.musa.synchronize()

fids32 = fids.to(torch.int32)
t0 = now()
order32 = torch.argsort(fids32, stable=True)
t_sort32 = ms(t0)
torch.musa.synchronize()

t0 = now()
counts = torch.bincount(fids, minlength=E + 1)[:E]
offs = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
t_bincount = ms(t0)

t0 = now()
counts_l = counts.tolist()
offs_l = offs.tolist()
t_tolist = ms(t0)
torch.musa.synchronize()

cnt = counts_l[:E]
print(f"[route] where={t_where:.2f} sort_i64={t_sort64:.2f} sort_i32={t_sort32:.2f} "
      f"bincount={t_bincount:.2f} tolist(2x sync)={t_tolist:.2f}ms | "
      f"cnt max={max(cnt)} mean={SLOTS/E:.1f} min={min(cnt)}", flush=True)

# ---------------------------------------------------------------- 2-6 每批
# 模拟真实调用：6 个 64 专家批次（span=64，连续专家）
batches = [list(range(b, b + BMM_N)) for b in range(0, E, BMM_N)]

idx_buf = torch.zeros((BMM_N, CAP), dtype=torch.long, device=dev)
out32 = torch.zeros(T, H, device=dev, dtype=torch.float32)
w13_buf = torch.empty((BMM_N, H, 2 * I), dtype=torch.bfloat16, device=dev)

agg = {k: 0.0 for k in ("idxfill", "gather_x", "sel", "gsel", "expand13", "expand2",
                        "bmm13", "swiglu", "bmm2", "scatter", "scatter1")}
mstats = []
n_batch = 0


def compute_batch(group, do_scatter_per_expert=True):
    global n_batch
    lo = min(group)
    tasks = []
    for e in group:
        c, o0 = counts_l[e], offs_l[e]
        while c > 0:
            n = min(c, CAP)
            tasks.append((e, o0, n))
            o0 += n
            c -= n

    for b0 in range(0, len(tasks), BMM_N):
        batch = tasks[b0:b0 + BMM_N]
        gn = len(batch)
        Mmax = max(t[2] for t in batch)
        mstats.append((gn, Mmax, sum(t[2] for t in batch)))

        t0 = now()
        idx = idx_buf[:gn, :Mmax]
        idx.zero_()
        for j, (e, o0, cj) in enumerate(batch):
            idx[j, :cj] = order[o0:o0 + cj] // TOPK
        agg["idxfill"] += ms(t0)

        t0 = now()
        xg = xb.index_select(0, idx.reshape(-1)).view(gn, Mmax, H)
        agg["gather_x"] += ms(t0)

        t0 = now()
        sel = torch.tensor([e - lo for e, _, _ in batch], dtype=torch.long, device=dev)
        agg["sel"] += ms(t0)

        t0 = now()
        g13s = w13p[:gn].index_select(0, sel)
        g2s = w2p[:gn].index_select(0, sel)
        s13s = w13s[:gn].index_select(0, sel)
        s2s = w2s[:gn].index_select(0, sel)
        agg["gsel"] += ms(t0)

        t0 = now()
        w13_f8 = expand(g13s, s13s, lut).transpose(1, 2)
        agg["expand13"] += ms(t0)

        t0 = now()
        w2_f8 = expand(g2s, s2s, lut).transpose(1, 2)
        agg["expand2"] += ms(t0)

        t0 = now()
        xg8, sx = quant_rows(xg)
        gu = bmm_fp8(xg8, w13_f8, Mmax, 2 * I)
        agg["bmm13"] += ms(t0)

        t0 = now()
        gu = gu * sx.unsqueeze(-1)
        act = torch.nn.functional.silu(gu[..., :I]) * gu[..., I:]
        act8, sa = quant_rows(act)
        agg["swiglu"] += ms(t0)

        t0 = now()
        y = bmm_fp8(act8, w2_f8, Mmax, H)
        y = y * sa.unsqueeze(-1)
        agg["bmm2"] += ms(t0)

        t0 = now()
        if do_scatter_per_expert:
            for j, (e, o0, cj) in enumerate(batch):
                sel_tok = order[o0:o0 + cj]
                out32.index_add_(0, sel_tok // TOPK, y[j, :cj].float() * flat_w[sel_tok].unsqueeze(-1))
            agg["scatter"] += ms(t0)
        else:
            # 合并版：按槽位顺序重排 y 行，然后整批一次 index_add_
            parts = []
            toks = []
            for j, (e, o0, cj) in enumerate(batch):
                sel_tok = order[o0:o0 + cj]
                parts.append(y[j, :cj].float() * flat_w[sel_tok].unsqueeze(-1))
                toks.append(sel_tok // TOPK)
            out32.index_add_(0, torch.cat(toks, 0), torch.cat(parts, 0))
            agg["scatter1"] += ms(t0)
        n_batch += 1


for b in batches:
    compute_batch(b, do_scatter_per_expert=True)
torch.musa.synchronize()
print(f"[perbatch] batches={n_batch} gn/mmax/real(前8): {mstats[:8]}", flush=True)

tot = sum(agg.values())
for k, v in sorted(agg.items(), key=lambda kv: -kv[1]):
    print(f"  {k:10s} {v:8.2f} ms  ({v/tot*100:5.1f}%)", flush=True)
print(f"[layer] 六批合计 = {tot:.2f} ms（host 计时，含隐式同步）", flush=True)

# 单批 device 时间（一次同步，只在最后算差值）
e0 = torch.musa.Event(enable_timing=True)
e1 = torch.musa.Event(enable_timing=True)
e0.record()
compute_batch(batches[0], do_scatter_per_expert=True)
e1.record()
torch.musa.synchronize()
print(f"[dev] 单批(64 专家, Mmax={mstats[-1][1]}) device 时间 = {e0.elapsed_time(e1):.2f} ms", flush=True)

# 合并散播对照（同一批）
for name, per in (("per-expert", True), ("merged-1x", False)):
    torch.musa.synchronize()
    t0 = now()
    for _ in range(3):
        compute_batch(batches[0], do_scatter_per_expert=per)
    torch.musa.synchronize()
    print(f"[scatter-ab] {name}: 单批总 {(now()-t0)/3*1e3:.2f} ms", flush=True)

print("[done]", flush=True)
