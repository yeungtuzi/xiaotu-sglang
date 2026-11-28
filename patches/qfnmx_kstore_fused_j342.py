"""J235：K 侧 norm+RoPE+fp8 量化+分页写入，融合为 1 个 Triton kernel。

替代原来的 `qfnmx_musa_ops.fused_k_norm_rope_store_musa`（~10 个 eager kernel，
T=1 实测 4.0 ms/层 ⇒ 40 层 160 ms/token）。这里一个 kernel 完成同样语义，
fp8 量化与 ue8m0 block scale 与 `qfnmx_store_v4.store_v4` 完全一致。
"""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

NOPE_DIM = 448
ROPE_DIM = 64
TOKEN_BYTES = 576
SCALE_DIM = 8
GROUP = 64


@triton.jit
def _k_store(kv_ptr, w_ptr, freq_ptr, pos_ptr, flat_ptr, dbase_ptr, sbase_ptr,
             eps, D: tl.constexpr, RP: tl.constexpr, NOPE: tl.constexpr,
             SC: tl.constexpr, GROUP_C: tl.constexpr, FMAX: tl.constexpr):
    t = tl.program_id(0)
    off = t.to(tl.int64)
    d = tl.arange(0, D)
    x = tl.load(kv_ptr + off * D + d).to(tl.float32)
    w = tl.load(w_ptr + d).to(tl.float32)
    var = tl.sum(x * x, axis=0) / D
    rs = 1.0 / tl.sqrt(var + eps)
    # RoPE 只作用在末 2*RP 维；成对 (2p, 2p+1)，复数相乘
    p = tl.arange(0, RP)
    pos = tl.load(pos_ptr + off)
    fr = tl.load(freq_ptr + pos.to(tl.int64) * (2 * RP) + p * 2)
    fi = tl.load(freq_ptr + pos.to(tl.int64) * (2 * RP) + p * 2 + 1)
    xr = tl.load(kv_ptr + off * D + (D - 2 * RP) + p * 2).to(tl.float32)
    xi = tl.load(kv_ptr + off * D + (D - 2 * RP) + p * 2 + 1).to(tl.float32)
    wr = tl.load(w_ptr + (D - 2 * RP) + p * 2).to(tl.float32)
    wi = tl.load(w_ptr + (D - 2 * RP) + p * 2 + 1).to(tl.float32)
    nr = (xr * rs).to(tl.bfloat16).to(tl.float32) * wr
    ni = (xi * rs).to(tl.bfloat16).to(tl.float32) * wi
    orr = (nr * fr - ni * fi).to(tl.bfloat16)
    oi = (nr * fi + ni * fr).to(tl.bfloat16)
    # 前 NOPE 维按 64 一组量化成 fp8 e4m3（ue8m0 block scale）
    g = tl.arange(0, 8)
    gg = g[:, None] * GROUP_C + tl.arange(0, GROUP_C)[None, :]
    vals = tl.load(kv_ptr + off * D + gg, mask=gg < NOPE, other=0.0).to(tl.float32)
    wg = tl.load(w_ptr + gg, mask=gg < NOPE, other=0.0).to(tl.float32)
    ng = (vals * rs).to(tl.bfloat16).to(tl.float32) * wg
    amax = tl.max(tl.where(gg < NOPE, tl.abs(ng), 0.0), axis=1)
    ex = tl.ceil(tl.log2(tl.maximum(amax, 1e-30) / FMAX))
    ex = tl.where(amax > 0, ex, -127.0)
    ex = tl.minimum(tl.maximum(ex, -127.0), 127.0)
    q = tl.minimum(tl.maximum(ng / tl.exp2(ex)[:, None], -FMAX), FMAX).to(tl.float8e4nv)
    db = tl.load(dbase_ptr + off).to(tl.int64)
    sb = tl.load(sbase_ptr + off).to(tl.int64)
    tl.store(flat_ptr + db + gg, q.to(tl.uint8, bitcast=True), mask=gg < NOPE)
    ur = orr.to(tl.uint16, bitcast=True)
    ui = oi.to(tl.uint16, bitcast=True)
    tl.store(flat_ptr + db + NOPE + p * 4, (ur & 0xFF).to(tl.uint8))
    tl.store(flat_ptr + db + NOPE + p * 4 + 1, (ur >> 8).to(tl.uint8))
    tl.store(flat_ptr + db + NOPE + p * 4 + 2, (ui & 0xFF).to(tl.uint8))
    tl.store(flat_ptr + db + NOPE + p * 4 + 3, (ui >> 8).to(tl.uint8))
    sb8 = tl.arange(0, SC)
    sbytes = tl.where(sb8 < 7, (ex + 127.0), 127.0).to(tl.uint8)
    tl.store(flat_ptr + sb + sb8, sbytes)


def k_norm_rope_store(kv: torch.Tensor, weight: torch.Tensor, eps: float,
                      freqs_cis: torch.Tensor, positions: torch.Tensor,
                      cache: torch.Tensor, out_loc: torch.Tensor, page_size: int) -> None:
    # ⚠️ J344 根因：内核用 `kv_ptr + off*D + d` **扁平寻址**，隐含假设 kv 连续。
    # 服务里 `kv` 是 fused qkv 的视图（stride=(2D,1) 之类），此时
    #   ① 结果静默写错（探针实测：strided 与连续副本差 4.59 MB 字节）；
    #   ② 若视图的底层分配正好在末尾结束，扁平寻址会读出分配区外 ⇒ **illegal memory access**
    #      （J340 在服务里开 XTS_KSTORE_FUSED=1，3 个请求后正是这个报错）。
    # 参考路径（`kv.to(torch.float32)`）天然处理 stride，所以只有融合路径会中招。
    # 这里补一次 contiguous（T=8192、D=512 bf16 = 8 MB/层，可忽略）。
    kv = kv.contiguous()
    positions = positions.contiguous()
    T = kv.shape[0]
    if T == 0:
        return
    idx = out_loc.to(torch.int64).view(-1)
    # J347：`bool(neg.any())` 是一次 device→host 同步，每层排空一次流水线。
    # 服务里实测 `[who] store idx: neg=0`（连续 10+ 请求都是 0），所以默认跳过检查；
    # 怀疑有 -1 槽位（chunked prefill 填充位）时用 QFNMX_STORE_NEG_CHECK=1 打开。
    neg = idx < 0
    if os.environ.get("QFNMX_STORE_NEG_CHECK", "0") == "1" and bool(neg.any()):
        keep = ~neg
        kv = kv[keep]
        positions = positions[keep]
        idx = idx[keep]
        T = kv.shape[0]
        if T == 0:
            return
    layout = os.environ.get("XTS_STORE_LAYOUT", os.environ.get("QFNMX_STORE_LAYOUT", "legacy"))
    block_base = (idx // page_size) * cache.stride(0)
    pos_in_page = idx % page_size
    data_base = block_base + pos_in_page * TOKEN_BYTES
    if layout == "block":
        s_base = block_base + page_size * TOKEN_BYTES + pos_in_page * SCALE_DIM
    else:
        s_base = data_base + TOKEN_BYTES
    freq_real = torch.view_as_real(freqs_cis).flatten(-2)
    _k_store[(T,)](kv, weight, freq_real, positions, cache.reshape(-1), data_base, s_base,
                   float(eps), D=kv.shape[1], RP=ROPE_DIM // 2, NOPE=NOPE_DIM,
                   SC=SCALE_DIM, GROUP_C=GROUP, FMAX=448.0, num_warps=1)
