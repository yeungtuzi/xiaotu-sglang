"""qfnmx_fused_moe —— ds41f GPU prefill 的**融合 dequant + GEMM** grouped 内核。

为什么要这个（J190 实测）：现行逐专家路径在 T=2048 时整层 393 ms，其中
H2D 62 ms / 反量化 56 ms / **GEMM+归约 275 ms**；而单独测 GEMM 只有 36 ms（L2 假象），
读 35 MB bf16 权重的理论值是 23 µs/专家 ⇒ 现行路径有 ~30× 低效。

术语澄清（用户 2026-11-24 明确）：**SWA ≠ CED**。本文件与 SWA（sliding-window
attention，`sliding_window=128`，路径 `decoder_swa_bounded_replay`/`DecoderReplayTail`）
无关，也不实现 CED（causal encoder-decoder：20 编码层 + 20 解码层、decoder 全局 KV
由 encoder 末层隐状态投影、prefill 只跑编码器）。这里只做 MoE 融合算子。

本内核把"反量化 + gate/up + silu + down + 加权归约"全部放进 Triton，
**绝不物化 bf16 权重**，并按"专家分段"（segmentation）一次算完整层。

布局适配（与 xiaotu-llm 的 `_gate_up_kernel_split` 的关键差异）：
  * 他们的权重是 **K-major**（装载期在主机侧转置，需额外一份 277 GiB 宿主内存）；
  * 我们是 checkpoint 原样的 **n-major**：w13 [E, 2I, H/2]、w2 [E, H, I/2]。
    所以按 `[BN, BK/2]`（k 连续 ⇒ 合并访存）加载，**在寄存器/shared 里反量化后 `tl.trans`**，
    不占第二份宿主内存，也不付主机转置时间。

E2M1（fp4）解码：纯整数位运算（无 LUT gather），与 `_dequant_e2m1_nibble` 同式；
尺度 = ue8m0（group 32），`2^(b-127)`，幂次乘在 bf16 前一起做。
"""
import os

import torch
import triton
import triton.language as tl

GKS_I = 32                     # 宿主侧整型（group 32）
# ⚠️ 必须写成 tl.constexpr(...) 的**赋值**形式，且本文件**不能**有
# `from __future__ import annotations`（它会把注解变成字符串，Triton 认不出来）。
GKS = tl.constexpr(32)        # 内核里引用的同一常量


# ------------------------------------------------------------------ 解量化
@triton.jit
def _e2m1_nibble(nib):
    """4-bit E2M1 → f32（纯位运算；值域 {0,±0.5,±1,±1.5,±2,±3,±4,±6}）。"""
    nib = nib.to(tl.int32)
    sign = (nib >> 3) & 1
    ex = (nib >> 1) & 3
    man = nib & 1
    val_n = tl.math.exp2(ex.to(tl.float32) - 1.0) * (1.0 + 0.5 * man.to(tl.float32))
    val_s = 0.5 * man.to(tl.float32)
    val = tl.where(ex == 0, val_s, val_n)
    return tl.where(sign == 1, -val, val)


@triton.jit
def _gate_up_kernel(
    x_ptr, x_stride,
    tok_ptr, seg_ptr,
    w13_ptr, w13_n_stride, s13_ptr, s13_n_stride,
    inter_ptr, inter_ld,
    W13_E, S13_E,
    H: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    NS: tl.constexpr, TRANS: tl.constexpr = 1,
):
    """inter[g_rows, 0:2I] = x[tok] @ w13[e].T   （gate 在前 I 列，up 在后 I 列）。"""
    pid_e = tl.program_id(0)
    pid_n = tl.program_id(1)
    base = tl.load(seg_ptr + pid_e)
    end = tl.load(seg_ptr + pid_e + 1)
    if end <= base:
        return
    n = pid_n * BN + tl.arange(0, BN)
    # ⚠️ int64：单专家 w13 有 4.5 GB 量级，`pid_e * W13_E` 在 int32 下会溢出
    w_off = pid_e.to(tl.int64) * W13_E
    s_off = pid_e.to(tl.int64) * S13_E
    mt = 0
    while mt * BM < (end - base):
        g_rows = base + mt * BM + tl.arange(0, BM)
        rmask = g_rows < end
        toks = tl.load(tok_ptr + g_rows, mask=rmask, other=0)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for kk in tl.range(0, H, BK, num_stages=NS):
            a = tl.load(
                x_ptr + toks[:, None] * x_stride + (kk + tl.arange(0, BK))[None, :],
                mask=rmask[:, None], other=0.0)
            a_e, a_o = tl.split(tl.reshape(a, (BM, BK // 2, 2)))
            # n-major 合并访存：[BN, BK/2]（k 维连续）
            bro = tl.load(
                w13_ptr + w_off + n[:, None] * w13_n_stride
                + ((kk >> 1) + tl.arange(0, BK // 2))[None, :])
            w_lo = _e2m1_nibble(bro & 0x0F)
            w_hi = _e2m1_nibble((bro >> 4) & 0x0F)
            sc = tl.load(
                s13_ptr + s_off + n[:, None] * s13_n_stride
                + ((kk // GKS) + tl.arange(0, BK // GKS))[None, :])
            scf = tl.exp2(sc.to(tl.float32) - 127.0)
            # 每个 scale 覆盖 16 个打包字节 = 32 个 k 值 ⇒ 偶/奇两半共用同一 scale 行
            # 组号必须是 j // (GKS//2)（每个 group 的 32 个 k 值 = 16 偶 + 16 奇）
            # ⇒ 先按 (BN, BK/GKS, GKS//2) 广播再 reshape，不能写成 (BN, GKS//2, BK/GKS)
            sc_h = tl.reshape(
                tl.broadcast_to(scf[:, :, None], (BN, BK // GKS, GKS // 2)), (BN, BK // 2))
            b_lo = (w_lo * sc_h).to(tl.bfloat16)
            b_hi = (w_hi * sc_h).to(tl.bfloat16)
            if TRANS:
                b_lo = tl.trans(b_lo)
                b_hi = tl.trans(b_hi)
            acc = tl.dot(a_e.to(tl.bfloat16), b_lo, acc)
            acc = tl.dot(a_o.to(tl.bfloat16), b_hi, acc)
        tl.store(
            inter_ptr + g_rows[:, None] * inter_ld + n[None, :],
            acc.to(tl.bfloat16), mask=rmask[:, None])
        mt += 1


@triton.jit
def _down_kernel(
    inter_ptr, inter_ld,
    tok_ptr, wts_ptr, seg_ptr,
    w2_ptr, w2_n_stride, s2_ptr, s2_n_stride,
    out_ptr, out_ld,
    W2_E, S2_E,
    H: tl.constexpr, I: tl.constexpr, BM: tl.constexpr, BH: tl.constexpr,
    BK: tl.constexpr, NS: tl.constexpr, TRANS: tl.constexpr = 1,
):
    """out[tok] += wts * (silu(gate)*up) @ w2[e].T"""
    pid_e = tl.program_id(0)
    pid_h = tl.program_id(1)
    base = tl.load(seg_ptr + pid_e)
    end = tl.load(seg_ptr + pid_e + 1)
    if end <= base:
        return
    h = pid_h * BH + tl.arange(0, BH)
    w_off = pid_e.to(tl.int64) * W2_E
    s_off = pid_e.to(tl.int64) * S2_E
    mt = 0
    while mt * BM < (end - base):
        g_rows = base + mt * BM + tl.arange(0, BM)
        rmask = g_rows < end
        toks = tl.load(tok_ptr + g_rows, mask=rmask, other=0)
        wts = tl.load(wts_ptr + g_rows, mask=rmask, other=0.0).to(tl.float32)
        acc = tl.zeros((BM, BH), dtype=tl.float32)
        for kk in tl.range(0, I, BK, num_stages=NS):
            gate = tl.load(
                inter_ptr + g_rows[:, None] * inter_ld + (kk + tl.arange(0, BK))[None, :],
                mask=rmask[:, None], other=0.0).to(tl.float32)
            up = tl.load(
                inter_ptr + g_rows[:, None] * inter_ld + (I + kk + tl.arange(0, BK))[None, :],
                mask=rmask[:, None], other=0.0).to(tl.float32)
            sig = 1.0 / (1.0 + tl.math.exp(-gate))
            act = (gate * sig) * up
            act_e, act_o = tl.split(tl.reshape(act, (BM, BK // 2, 2)))
            bro = tl.load(
                w2_ptr + w_off + h[:, None] * w2_n_stride
                + ((kk >> 1) + tl.arange(0, BK // 2))[None, :])
            w_lo = _e2m1_nibble(bro & 0x0F)
            w_hi = _e2m1_nibble((bro >> 4) & 0x0F)
            sc = tl.load(
                s2_ptr + s_off + h[:, None] * s2_n_stride
                + ((kk // GKS) + tl.arange(0, BK // GKS))[None, :])
            scf = tl.exp2(sc.to(tl.float32) - 127.0)
            sc_h = tl.reshape(
                tl.broadcast_to(scf[:, :, None], (BH, BK // GKS, GKS // 2)), (BH, BK // 2))
            b_lo = (w_lo * sc_h).to(tl.bfloat16)
            b_hi = (w_hi * sc_h).to(tl.bfloat16)
            if TRANS:
                b_lo = tl.trans(b_lo)
                b_hi = tl.trans(b_hi)
            acc = tl.dot(act_e.to(tl.bfloat16), b_lo, acc)
            acc = tl.dot(act_o.to(tl.bfloat16), b_hi, acc)
        tl.atomic_add(
            out_ptr + toks[:, None] * out_ld + h[None, :],
            acc * wts[:, None], mask=rmask[:, None], sem="relaxed")
        mt += 1


# ------------------------------------------------------------- 分段（路由排序）
def build_segmentation(topk_ids: torch.Tensor, topk_weights: torch.Tensor, num_experts: int,
                       device=None):
    """把 [T,K] 路由压成按专家分段的排序列表（静态形状，可用 CUDA 图）。

    非法 id（<0 或 ≥E）归入"垃圾桶桶 E"，内核 grid=E 不会读它。
    返回 (sorted_tok[int32], sorted_wts[f32], seg_start[int32, E+1], A=T*K)。
    """
    T, K = topk_ids.shape
    dev = device or topk_ids.device
    ids = topk_ids.to(torch.int32).reshape(-1)
    wts = topk_weights.to(torch.float32).reshape(-1)
    tok_ids = torch.arange(T, device=dev, dtype=torch.int32).repeat_interleave(K)
    bad = (ids < 0) | (ids >= num_experts)
    ids_c = torch.where(bad, torch.full((), num_experts, dtype=torch.int32, device=dev), ids)
    order = torch.argsort(ids_c, stable=True)
    sorted_tok = tok_ids[order].to(torch.int32)
    sorted_wts = wts[order]
    counts = torch.zeros(num_experts + 1, dtype=torch.int32, device=dev)
    counts.scatter_add_(0, ids_c.long(), torch.ones_like(ids_c, dtype=torch.int32))
    counts = counts[:num_experts]
    seg_start = torch.cat(
        [torch.zeros(1, dtype=torch.int32, device=dev), torch.cumsum(counts, dim=0)]
    ).to(torch.int32)
    return sorted_tok, sorted_wts, seg_start, T * K


def scale_to_u8(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """把各种容器形态的 ue8m0 尺度转成 [rows, cols/32] 的 **uint8**（供内核直接读）。

    SGLang 里 fp4 专家尺度常见是 **int32 容器**（每个 int32 只放一个 ue8m0 字节），
    `view(uint8)` 会得到 4 倍列数 ⇒ 按小端取每 4 字节的第 0 个。
    """
    expected = (packed.shape[-1] * 2) // GKS_I
    # 实测真模型：w1/w3.scale 是 **float8_e8m0**（每元素 1 字节，shape 已是 [rows, cols/32]）
    # ⇒ 直接 view 成 uint8 即可；int32 容器形态保留兼容（每 4 字节取第 0 个）。
    su = scale.view(torch.uint8)
    if su.shape[-1] == expected:
        return su.contiguous()
    if su.shape[-1] == expected * 4:
        return su.reshape(scale.shape[0], expected, 4)[..., 0].contiguous()
    raise RuntimeError(
        f"scale 形状 {tuple(scale.shape)}（view 后 {tuple(su.shape)}）与期望列数 {expected} 不匹配")


# ------------------------------------------------------------------ 宿主封装
class LayerBuffers:
    """按形状复用 inter / out（每层新分配会让 reserved 逐层上涨）。"""
    _bufs: dict = {}

    @classmethod
    def get(cls, key, shape, dtype, device):
        k = (key, tuple(shape), str(dtype), str(device))
        t = cls._bufs.get(k)
        if t is None:
            t = torch.empty(shape, dtype=dtype, device=device)
            cls._bufs[k] = t
        return t


def moe_tile_launch(x, tok, wts, seg_local, w13, s13, w2, s2, inter, acc,
                    H, I, BM=64, BN=64, BK=64, BH=64, NS=2,
                    num_warps=8, num_warps_down=8, trans=1):
    """对**一个专家 tile** 发射 gate_up + down（权重已是该 tile 的视图）。

    调用方负责：把 `tok/wts/inter` 先按专家切成 `[seg[lo], seg[hi])` 的**视图**，
    并把 `seg` 平移到 0 起点。内核里 `pid_e` 只通过 `seg_ptr` 和专家 stride 寻址，
    而 `inter`/`tok` 全按局部行号索引 ⇒ 视图基址一加就回到全局行 ✓
    `acc` 是**全局** fp32 累加缓冲（内核用全局 token id 做原子加）⇒ 多 tile 自然累加 ✓
    """
    E_t = int(w13.shape[0])
    _gate_up_kernel[(E_t, triton.cdiv(2 * I, BN))](
        x, x.stride(0), tok, seg_local,
        w13, w13.stride(1), s13, s13.stride(1),
        inter, inter.stride(0), w13.stride(0), s13.stride(0),
        H=H, BM=BM, BN=BN, BK=BK, NS=NS, TRANS=trans, num_warps=num_warps,
    )
    _down_kernel[(E_t, triton.cdiv(H, BH))](
        inter, inter.stride(0), tok, wts, seg_local,
        w2, w2.stride(1), s2, s2.stride(1),
        acc, acc.stride(0), w2.stride(0), s2.stride(0),
        H=H, I=I, BM=BM, BH=BH, BK=BK, NS=NS, TRANS=trans, num_warps=num_warps_down,
    )


def fused_moe_layer(x, topk_ids, topk_weights, w13, s13, w2, s2, out=None,
                    H=None, I=None, E=None, BM=64, BN=64, BK=64, BH=64, NS=2,
                    num_warps=8, num_warps_down=8, trans=1):
    """整层 routed MoE：分段 → gate_up 融合内核 → down 融合内核（加权累加进 out）。

    w13: [E, 2I, H/2] uint8（n-major，checkpoint 原样）；s13: [E, 2I, H/32] uint8
    w2 : [E, H, I/2] uint8；s2: [E, H, I/32] uint8
    """
    T = x.shape[0]
    H = int(H or x.shape[1])
    I = int(I or w2.shape[-1] * 2)
    E = int(E or w13.shape[0])
    dev = x.device
    if out is None:
        out = torch.zeros((T, H), dtype=torch.bfloat16, device=dev)
    if T == 0:
        return out
    tok, wts, seg, A = build_segmentation(topk_ids, topk_weights, E, dev)
    inter = LayerBuffers.get(("inter", H, I), (A, 2 * I), torch.bfloat16, dev)
    # ⚠️ MUSA 的 Triton **不支持 bf16 原子加**（实测：atomic_add does not support bf16）
    # ⇒ 像 xiaotu-llm 的 `_down_acc_is_fp32` 一样，先累加到 fp32，最后一次 cast。
    acc = LayerBuffers.get(("acc", H), (T, H), torch.float32, dev)
    acc.zero_()
    moe_tile_launch(x, tok, wts, seg, w13, s13, w2, s2, inter, acc, H, I,
                    BM=BM, BN=BN, BK=BK, BH=BH, NS=NS,
                    num_warps=num_warps, num_warps_down=num_warps_down, trans=trans)
    out.copy_(acc)
    return out


# ------------------------------------------------------------------ 自测
def _reference(x, topk_ids, topk_weights, w13_u8, s13_u8, w2_u8, s2_u8, H, I, E):
    """纯 torch 参考：逐专家反量化 + 三段 GEMM（慢，但语义一目了然）。"""
    import sys
    sys.path.insert(0, "/h/sglang-qsa/python")
    from sglang.srt.layers.moe.qfnmx_cpu_moe import dequant_fp4

    T = x.shape[0]
    K = topk_ids.shape[1]
    out = torch.zeros((T, H), dtype=torch.float32, device=x.device)
    xf = x.to(torch.float32)
    for e in range(E):
        sel = (topk_ids == e).nonzero()
        if sel.numel() == 0:
            continue
        rows, slots = sel[:, 0], sel[:, 1]
        w13 = dequant_fp4(w13_u8[e], s13_u8[e]).to(torch.float32)
        w2 = dequant_fp4(w2_u8[e], s2_u8[e]).to(torch.float32)
        xi = xf.index_select(0, rows)
        half = w13.shape[0] // 2
        g = xi @ w13[:half].T
        u = xi @ w13[half:].T
        act = torch.nn.functional.silu(g) * u
        y = act @ w2.T
        out.index_add_(0, rows, y * topk_weights[rows, slots].unsqueeze(-1))
    return out.to(torch.bfloat16)


def _selftest():
    dev = torch.device("musa")
    torch.manual_seed(0)
    E, H, I = 8, 512, 256
    T, Kc = 96, 4
    w13 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device=dev)
    w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=dev)
    s13 = torch.randint(120, 130, (E, 2 * I, H // GKS_I), dtype=torch.uint8, device=dev)
    s2 = torch.randint(120, 130, (E, H, I // GKS_I), dtype=torch.uint8, device=dev)
    x = (torch.randn(T, H, device=dev) * 0.1).to(torch.bfloat16)
    ids = torch.randint(0, E, (T, Kc), dtype=torch.int32, device=dev)
    wts = torch.softmax(torch.randn(T, Kc, device=dev), dim=-1)

    out = fused_moe_layer(x, ids, wts, w13, s13, w2, s2, H=H, I=I, E=E)
    ref = _reference(x, ids, wts, w13, s13, w2, s2, H, I, E)
    d = (out.float() - ref.float()).abs()
    rel = d.max().item() / (ref.float().abs().max().item() + 1e-12)
    print(f"[selftest] max|diff|={d.max().item():.3e}  rel={rel:.3e}  "
          f"{'PASS' if rel < 3e-2 else 'FAIL'}")
    return rel < 3e-2


def _perf(T=2048, E=384, H=5120, I=2304, iters=5):
    """与线上逐专家路径同输入的性能对照（真实形状）。"""
    import time
    dev = torch.device("musa")
    torch.manual_seed(0)
    print(f"[perf] T={T} E={E} H={H} I={I}", flush=True)
    w13 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device=dev)
    w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=dev)
    s13 = torch.full((E, 2 * I, H // GKS_I), 127, dtype=torch.uint8, device=dev)
    s2 = torch.full((E, H, I // GKS_I), 127, dtype=torch.uint8, device=dev)
    x = (torch.randn(T, H, device=dev) * 0.05).to(torch.bfloat16)
    ids = torch.randint(0, E, (T, 6), dtype=torch.int32, device=dev)
    wts = torch.softmax(torch.randn(T, 6, device=dev), dim=-1)
    out = torch.zeros((T, H), dtype=torch.bfloat16, device=dev)
    for tag, kw in (("BM64/BN64/BH64/W8", dict(BM=64, BN=64, BH=64, num_warps=8)),
                    ("BM64/BN128/BH128/W8", dict(BM=64, BN=128, BH=128, num_warps=8)),
                    ("BM128/BN64/BH64/W8", dict(BM=128, BN=64, BH=64, num_warps=8)),
                    ("BM64/BN64/BH64/W4", dict(BM=64, BN=64, BH=64, num_warps=4))):
        try:
            fused_moe_layer(x, ids, wts, w13, s13, w2, s2, out=out, H=H, I=I, E=E, **kw)
            torch.musa.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                fused_moe_layer(x, ids, wts, w13, s13, w2, s2, out=out, H=H, I=I, E=E, **kw)
            torch.musa.synchronize()
            dt = (time.perf_counter() - t0) / iters
            print(f"  {tag:22s} {dt*1000:8.1f} ms/层   "
                  f"({dt/40*40*1000:.1f} ms 40层 ⇒ {T/(dt*40):.0f} tok/s @T={T})", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"  {tag:22s} FAIL {type(e).__name__}: {str(e)[:100]}", flush=True)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "perf":
        _perf()
    else:
        ok = _selftest()
        raise SystemExit(0 if ok else 1)