"""QFNMX MoE fp8 路径：MXFP4 专家 → fp8 权重（尺度折叠）+ 纯 fp8 TileLang GEMM。

设计与实测依据见 `dev-docs/DESIGN_MOE_FP8_INTEGRATION.md` 与
`dev-docs/KERNEL_AB_TILELANG.md` 2c 节：

  * 权重侧无损：fp4 的 8 个幅值在 E4M3 里精确可表示；折叠基准取每行
    (expert × 输出通道) 的 E8M0 最大值 `m`，`w_fp8 = fp4 × 2^(s-m)`，
    收尾把 `2^(m-127)` 乘回输出列（E8M0 偏置 127）。实测权重还原 rel=0。
  * GEMM 是**纯 fp8**（BM=128, BN=256, BK=128）⇒ 实测 215 TFLOPS。
  * 激活按 per-token 量化成 fp8（复用模型既有的 block-FP8 口径）。
  * 端到端与 bf16 路径的偏差 rel≈2.95e-03（与 156 个 block-FP8 投影同量级）。

开关：`QFNMX_MOE_FP8=1`（默认 0，走原有 Triton int4 路径）。
"""
import os
from typing import Dict, Optional, Tuple

import torch

_MXFP4_LUT_VALS = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def qfnmx_moe_fp8_enabled() -> bool:
    return os.environ.get("QFNMX_MOE_FP8", "0") == "1"


# --------------------------------------------------------------------------
# TileLang kernels（懒编译，编译一次后缓存）
# --------------------------------------------------------------------------
_KT: Dict[tuple, object] = {}


def _tl():
    import tilelang
    import tilelang.language as T

    return tilelang, T


def _pass_cfg(tilelang):
    return {
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    }


def _build_unpack(NB: int, KB: int, bn: int = 16, bk: int = 2048, threads: int = 256):
    """fp4(打包) + E8M0 → fp8（尺度已折叠，按行基准 m 归一）。

    输入 W[NB, KB//2] uint8、S[NB, KB//32] uint8、Mn[NB] uint8（行最大值）、
    PAIR[16, 256] int32（成对表：d → 两个 fp8 字节），输出 O16[NB, KB//2] uint16。
    """
    key = ("unpack", NB, KB, bn, bk, threads)
    if key in _KT:
        return _KT[key]
    tilelang, T = _tl()

    @tilelang.jit(pass_configs=_pass_cfg(tilelang))
    def build(NB, KB, bn, bk, threads):
        @T.prim_func
        def main(
            W: T.Tensor((NB, KB // 2), "uint8"),
            S: T.Tensor((NB, KB // 32), "uint8"),
            Mn: T.Tensor((NB,), "uint8"),
            PAIR: T.Tensor((16, 256), "int32"),
            O16: T.Tensor((NB, KB // 2), "uint16"),
        ):
            with T.Kernel(T.ceildiv(NB, bn), KB // bk, threads=threads) as (bx, bk_i):
                for i, j in T.Parallel(bn, bk // 2):
                    row = bx * bn + i
                    jj = bk_i * (bk // 2) + j
                    d = T.Cast("int32", Mn[row]) - T.Cast("int32", S[row, (2 * jj) // 32])
                    O16[row, jj] = T.Cast("uint16", PAIR[d, W[row, jj]])

        return main

    kern = build(NB, KB, bn, bk, threads)
    _KT[key] = kern
    return kern


def _build_gather_fp8(P_src: int, P_out: int, K: int, bm: int = 128, bk: int = 512,
                      threads: int = 256):
    """按行号把 fp8 张量重排（`out[i] = A[rows[i]]`）。

    为什么自己写：**MUSA 的 torch 上 float8 的 `index_select`/高级索引未实现**
    （`IndexMusa` / `IndexSelect unsupported`），只能先转 bf16 再 gather，
    等于多一次 2× 的读写。这里用 TileLang 直接做 fp8 行拷贝（逐元素 1 字节，
    合并访存），既省内存流量，也补上了 MUSA 的这个缺口。
    行号会被夹到 `[0, P_src)`，便于直接复用带哨兵的 `sorted_token_ids`。
    """
    key = ("gather_fp8", P_src, P_out, K, bm, bk, threads)
    if key in _KT:
        return _KT[key]
    tilelang, T = _tl()

    @tilelang.jit(pass_configs=_pass_cfg(tilelang))
    def build(P_src, P_out, K, bm, bk, threads):
        NB = (P_out + bm - 1) // bm

        @T.prim_func
        def main(
            A: T.Tensor((P_src, K), "float8_e4m3fn"),
            Rows: T.Tensor((NB * bm,), "int32"),
            O: T.Tensor((P_out, K), "float8_e4m3fn"),
        ):
            with T.Kernel(K // bk, NB, threads=threads) as (bx, by):
                for i, kk in T.Parallel(bm, bk):
                    r = T.max(T.min(Rows[by * bm + i], P_src - 1), 0)
                    O[by * bm + i, bx * bk + kk] = A[r, bx * bk + kk]

        return main

    kern = build(P_src, P_out, K, bm, bk, threads)
    _KT[key] = kern
    return kern


def _gather_rows_fp8(x8: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """fp8 行重排（MUSA 缺失能力的 TileLang 实现）。"""
    if x8.dtype != torch.float8_e4m3fn:
        return x8.index_select(0, rows)
    P_src, K = x8.shape
    P_out = rows.numel()
    bm, bk = 128, 512
    nb = (P_out + bm - 1) // bm
    if P_out % bm:
        rows = torch.cat(
            [rows, torch.zeros(bm - P_out % bm, dtype=rows.dtype, device=rows.device)]
        )
    out = torch.empty((nb * bm, K), dtype=x8.dtype, device=x8.device)
    _build_gather_fp8(P_src, nb * bm, K, bm, bk)(x8, rows.to(torch.int32), out)
    return out[:P_out]


def _build_gemm(
    P: int, N: int, K: int, E: int, bm: int, bn: int, bk: int, stages: int, threads: int,
    identity_rows: bool = True,
):
    """带路由 gather + epilogue 缩放的 fp8 GEMM（静态形状，按 (P,N,K) 缓存）。

    A8 [P, K] fp8(已 per-token 量化)、Ascale [P] f32、
    W8 [E*N, K] fp8、ColScale [E*N] f32、
    RowSrc [P_pad] int32（sorted_token_ids：块内行 -> token 槽位）、
    BlockExpert [PB] int32（每块的 expert 编号）、
    输出 Cout [P, N] bf16。

    行号 >= P 的 padded 槽位写 0。
    """
    key = ("gemm", P, N, K, E, bm, bn, bk, stages, threads, identity_rows)
    if key in _KT:
        return _KT[key]
    tilelang, T = _tl()

    @tilelang.jit(pass_configs=_pass_cfg(tilelang))
    def build(P, N, K, E, bm, bn, bk, stages, threads, IDENTITY_ROWS):
        NPB = (P + bm - 1) // bm          # 块的个数（与 RowSrc 长度一致）
        PB = max(NPB, 1)

        @T.prim_func
        def main(
            A8: T.Tensor((P, K), "float8_e4m3fn"),
            Ascale: T.Tensor((P,), "float32"),
            W8: T.Tensor((E * N, K), "float8_e4m3fn"),
            ColScale: T.Tensor((E * N,), "float32"),
            RowSrc: T.Tensor((PB * bm,), "int32"),
            BlockExpert: T.Tensor((PB,), "int32"),
            Cout: T.Tensor((P, N), "bfloat16"),
        ):
            with T.Kernel(T.ceildiv(N, bn), PB, threads=threads) as (bx, by):
                As = T.alloc_shared((bm, bk), "float8_e4m3fn")
                Bs = T.alloc_shared((bn, bk), "float8_e4m3fn")
                As_ = T.alloc_shared((bm,), "float32")
                Cs = T.alloc_shared((bn,), "float32")
                Rows = T.alloc_shared((bm,), "int32")
                Cl = T.alloc_fragment((bm, bn), "float32")
                T.clear(Cl)
                e = T.max(BlockExpert[by], 0)
                for i in T.Parallel(bm):
                    Rows[i] = RowSrc[by * bm + i]
                    # identity 模式下 A 已按 sorted 顺序排好 ⇒ 尺度也必须按顺序取，
                    # 不能再用 RowSrc 去索引（那是"原槽位"的语义）。
                    As_[i] = Ascale[by * bm + i]
                for n in T.Parallel(bn):
                    Cs[n] = ColScale[e * N + bx * bn + n]
                for k in T.Pipelined(T.ceildiv(K, bk), num_stages=stages):
                    if IDENTITY_ROWS:
                        # A 已在 driver 侧按 sorted 顺序预排好 ⇒ 顺序读（向量化），
                        # 避免"每元素一次全球 gather"这个真实瓶颈。
                        T.copy(A8[by * bm, k * bk], As)
                    else:
                        for i, kk in T.Parallel(bm, bk):
                            r = Rows[i]
                            As[i, kk] = T.if_then_else(
                                r < P,
                                A8[T.min(r, P - 1), k * bk + kk],
                                T.Cast("float8_e4m3fn", T.float32(0.0)),
                            )
                    T.copy(W8[e * N + bx * bn, k * bk], Bs)
                    T.gemm(As, Bs, Cl, transpose_B=True)
                for i, j in T.Parallel(bm, bn):
                    Cl[i, j] = Cl[i, j] * As_[i] * Cs[j]
                if IDENTITY_ROWS:
                    T.copy(Cl, Cout[by * bm, bx * bn])
                else:
                    for i, j in T.Parallel(bm, bn):
                        r = Rows[i]
                        if r < P:
                            Cout[r, bx * bn + j] = T.Cast("bfloat16", Cl[i, j])

        return main

    kern = build(P, N, K, E, bm, bn, bk, stages, threads, identity_rows)
    _KT[key] = kern
    return kern


# --------------------------------------------------------------------------
# fp8 权重缓存（每层一份，滚动复用：键是 w13 的 data_ptr）
# --------------------------------------------------------------------------
_W_CACHE: Dict[int, dict] = {}
_PAIR_CACHE: Dict[int, torch.Tensor] = {}
_MAX_LAYER_CACHE = 2


def _pair_table(device) -> torch.Tensor:
    key = int(device.index or 0)
    t = _PAIR_CACHE.get(key)
    if t is None:
        lut = torch.tensor(_MXFP4_LUT_VALS, dtype=torch.float32, device=device)
        pair = torch.zeros((16, 256), dtype=torch.int32, device=device)
        byte_rows = []
        for d in range(16):
            vals = lut * (2.0 ** (-d))
            b8 = vals.to(torch.float8_e4m3fn).view(torch.uint8).to(torch.int64)
            byte_rows.append(b8.cpu().tolist())
        for d in range(16):
            row = byte_rows[d]
            for byte in range(256):
                pair[d, byte] = int(row[byte & 15]) | (int(row[byte >> 4]) << 8)
        _PAIR_CACHE[key] = pair
        t = pair
    return t


def _prep_one(w_packed: torch.Tensor, w_scale: torch.Tensor, pair: torch.Tensor):
    """[NB, K/2] u8 + [NB, K/32] u8 -> (fp8 [NB,K], col_scale [NB])"""
    NB, KH = w_packed.shape
    K = KH * 2
    w_flat = w_packed.reshape(NB, KH).contiguous()
    s_flat = w_scale.reshape(NB, K // 32).contiguous()
    m_n = s_flat.amax(dim=-1).contiguous()                     # uint8 [NB]
    col = torch.pow(
        torch.tensor(2.0, device=w_packed.device), (m_n.float() - 127.0)
    ).to(torch.float32)
    out = torch.empty((NB, K), dtype=torch.float8_e4m3fn, device=w_packed.device)
    # bk 必须整除 K（否则尾部列不会被写入）
    bk = 2048
    while bk > 32 and K % bk != 0:
        bk //= 2
    kern = _build_unpack(NB, K, bk=bk)
    kern(w_flat, s_flat, m_n, pair, out.view(torch.uint16).view(NB, KH))
    return out, col


def get_fp8_weights(w13: torch.Tensor, s13: torch.Tensor, w2: torch.Tensor, s2: torch.Tensor):
    """把本层的 MXFP4 权重转成 fp8（带缓存）。返回 (w13_fp8, col13, w2_fp8, col2)。"""
    key = int(w13.data_ptr())
    ent = _W_CACHE.get(key)
    if ent is not None:
        return ent
    pair = _pair_table(w13.device)
    E, N13, _ = w13.shape
    w13_fp8, col13 = _prep_one(w13.reshape(E * N13, -1), s13.reshape(E * N13, -1), pair)
    E2, N2, _ = w2.shape
    w2_fp8, col2 = _prep_one(w2.reshape(E2 * N2, -1), s2.reshape(E2 * N2, -1), pair)
    ent = (
        w13_fp8.view(E, N13, -1),
        col13,
        w2_fp8.view(E2, N2, -1),
        col2,
    )
    if len(_W_CACHE) >= _MAX_LAYER_CACHE:
        _W_CACHE.clear()
    _W_CACHE[key] = ent
    return ent


def _quant_rows(x: torch.Tensor):
    """per-token fp8 量化，返回 (x8, scale) 使 x ≈ x8 * scale[:, None]。"""
    amax = x.float().abs().amax(dim=-1).clamp_min(1e-8)
    scale = (amax / 448.0).to(torch.float32)
    x8 = (x.float() / scale[:, None]).to(torch.float8_e4m3fn)
    return x8, scale


def qfnmx_moe_fp8_forward(
    hidden_states: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    activation: str = "silu",
) -> torch.Tensor:
    """MXFP4 专家的 fp8 前向（prefill 大 batch 用）。语义与 fused_experts 对齐。"""
    from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
        moe_align_block_size,
    )

    num_tokens, K = hidden_states.shape
    topk = topk_ids.shape[1]
    E = w13.shape[0]
    N13 = w13.shape[1]          # 2 * I（本 rank）
    I = N13 // 2
    P = num_tokens * topk
    BM = 128
    w13_fp8, col13, w2_fp8, col2 = get_fp8_weights(w13, s13, w2, s2)

    sorted_ids, expert_ids, num_post = moe_align_block_size(topk_ids, BM, E)
    num_post = int(num_post.item()) if torch.is_tensor(num_post) else int(num_post)
    npb = (num_post + BM - 1) // BM
    need = npb * BM
    P_pad = need
    if sorted_ids.numel() > need:      # align 返回的是 max 容量，按实际块数裁掉
        sorted_ids = sorted_ids[:need]
    if expert_ids.numel() > npb:
        expert_ids = expert_ids[:npb]
    if expert_ids.numel() < npb:       # 理论上不会，兜底
        expert_ids = torch.cat(
            [
                expert_ids,
                torch.zeros(npb - expert_ids.numel(), dtype=torch.int32, device=expert_ids.device),
            ]
        )
    if sorted_ids.numel() < need:
        pad = need - sorted_ids.numel()
        sorted_ids = torch.cat(
            [sorted_ids, torch.full((pad,), P, dtype=sorted_ids.dtype, device=sorted_ids.device)]
        )

    # 槽位 s 的 token = s // topk。
    # ⚠️ 必须在 **bf16** 上做 gather：MUSA 的 float8 高级索引（IndexMusa）未实现。
    slot_of_token = torch.arange(num_tokens, device=hidden_states.device).repeat_interleave(topk)
    slot_hidden = hidden_states.index_select(0, slot_of_token)     # [P, K] bf16

    need = npb * BM
    rows = sorted_ids[:need].to(torch.int64).clamp(max=P - 1)
    if need < P_pad:
        rows = torch.cat(
            [rows, torch.zeros(P_pad - need, dtype=torch.int64, device=rows.device)]
        )
    elif need > P_pad:
        rows = rows[:P_pad]

    # 按 sorted 顺序预排 A：先量化成 fp8（P 行），再用**自写的 TileLang fp8 gather**
    # 一次性重排到 P_pad 行。MUSA 的 torch 上 float8 的 index_select 未实现，
    # 走 bf16 绕行会多一倍读写（实测 0.82 ms vs 0.35 ms，且多占 335 MB）。
    h8_p, asc_p = _quant_rows(slot_hidden)                          # [P, K] fp8
    a8 = _gather_rows_fp8(h8_p, rows)                               # [P_pad, K] fp8
    asc = asc_p[rows]

    gate_up = torch.empty((P_pad, N13), dtype=torch.bfloat16, device=hidden_states.device)
    _build_gemm(P_pad, N13, K, E, BM, 256, 128, 3, 256)(
        a8,
        asc,
        w13_fp8.view(-1, K),
        col13,
        rows.to(torch.int32),
        expert_ids,
        gate_up,
    )

    # ⚠️ 不能切 [:P]：sorted 顺序里真实槽位与哨兵**交错**（每个 expert 一块），
    # 真实行可以出现在 P_pad 内的任意位置。整段 P_pad 都要走完，
    # 最后再用 keep 掩码收回。
    act = gate_up
    g, u = act[:, :I], act[:, I:]
    if activation == "silu":
        act2 = (torch.nn.functional.silu(g.float()) * u.float()).to(torch.bfloat16)
    else:
        act2 = (torch.nn.functional.gelu(g.float()) * u.float()).to(torch.bfloat16)

    a2_8, a2_scale = _quant_rows(act2)

    out_sorted = torch.empty((P_pad, K), dtype=torch.bfloat16, device=hidden_states.device)
    _build_gemm(P_pad, K, I, E, BM, 256, 64, 3, 256)(
        a2_8,
        a2_scale,
        w2_fp8.view(-1, I),
        col2,
        rows.to(torch.int32),
        expert_ids,
        out_sorted,
    )

    # 按 sorted 顺序收回。⚠️ 必须用 keep 掩码：对齐是**按 expert 分块**填充的，
    # 每个 expert 的真实槽位在前、哨兵在后 ⇒ 前 P 行里混着哨兵，
    # 直接取 [:P] 会把哨兵也收进来（这是 rel≈1.0 的原因）。
    keep = (sorted_ids[:P_pad] < P)
    slot_sorted = sorted_ids[:P_pad][keep].to(torch.int64)
    w = topk_weights.reshape(-1).to(torch.float32)[slot_sorted]
    out = torch.zeros((num_tokens, K), dtype=torch.float32, device=hidden_states.device)
    out.index_add_(0, slot_of_token[slot_sorted], out_sorted[:P_pad][keep].float() * w[:, None])
    return out.to(hidden_states.dtype)
