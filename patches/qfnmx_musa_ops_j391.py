"""MUSA 上替换 qsa 的 nvcc-JIT 融合内核（第一版：正确性优先，热点后续再换 Triton）。

被替换的 JIT 内核（都在 `kernels/ops/attention/dsv4/norm_rope.py`）：
- `fused_q_norm_rope`       : 主 MLA 的 Q —— 无权重 RMSNorm（rtol: rsqrt(mean(x^2)+eps)）+ RoPE(末 64 维)
- `fused_norm_rope_inplace` : 无权重 RMSNorm + RoPE，原地
两者都是 **weightless**（JIT 源码 `main_norm_rope.cuh` 确认：只乘 `rsqrt(mean(x^2)+eps)`，不乘 weight）。

RoPE 约定：交错式 `(2i, 2i+1)` 成对旋转，`freqs_cis` 为复数表，按 position 取行。
这里复用 qsa 自带的 Triton 实现 `apply_rotary_emb_triton`（rope.py），RMSNorm 用 torch。
"""
from __future__ import annotations
import os
import sys

from typing import Optional

import torch
import triton
import triton.language as tl


_OPS_TIMING = {}
_OPS_ON = __import__("os").environ.get("QFNMX_OPS_TIMING") == "1"


def _timed(name):
    def deco(fn):
        if not _OPS_ON:
            return fn

        def wrapper(*a, **k):
            import time as _t

            t0 = _t.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                st = _OPS_TIMING.setdefault(name, [0, 0.0])
                st[0] += 1
                st[1] += _t.perf_counter() - t0
                if st[0] % int(__import__('os').environ.get('QFNMX_OPS_TIMING_EVERY', '200')) == 0:
                    print(
                        f"[qfnmx ops] {name}: calls={st[0]} total={st[1]:.2f}s "
                        f"avg={st[1]/st[0]*1000:.2f}ms",
                        flush=True,
                    )

        return wrapper

    return deco


def _rms_norm_weightless(x: torch.Tensor, eps: float) -> torch.Tensor:
    v = x.to(torch.float32).pow(2).mean(dim=-1, keepdim=True)
    return (x.to(torch.float32) * torch.rsqrt(v + eps)).to(x.dtype)


@_timed('fused_q_norm_rope_triton')
def fused_q_norm_rope_triton(
    q_input: torch.Tensor,
    q_output: torch.Tensor,
    eps: Optional[float],
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
) -> None:
    """等价于 JIT 的 `fused_q_norm_rope`：可选 RMSNorm + 末 rope_dim 维 RoPE，写入 q_output。"""
    from sglang.kernels.ops.attention.dsv4.rope import apply_rotary_emb_triton
    if __import__("os").environ.get("XTS_QFUSED", __import__("os").environ.get("QFNMX_QFUSED", "0")) == "1" and q_input.dim() == 3:
        # J236：1 个 Triton kernel 完成 norm+rope+写 q_out（原路径 ~8 次 launch）
        from sglang.kernels.ops.attention.dsv4.qfnmx_q_fused import q_norm_rope_fused

        q_norm_rope_fused(q_input, q_output, eps, freqs_cis, positions, q_input.shape[-2])
        return

    if eps is not None:
        q_output.copy_(_rms_norm_weightless(q_input, float(eps)))
    else:
        q_output.copy_(q_input)

    rope_dim = 2 * freqs_cis.shape[-1]
    tail = q_output[..., -rope_dim:]
    apply_rotary_emb_triton(tail, freqs_cis, positions=positions)


@_timed('fused_norm_rope_inplace_triton_musa')
def fused_norm_rope_inplace_triton_musa(
    kv: torch.Tensor,
    weight: Optional[torch.Tensor],
    eps: float,
    freq_cis: torch.Tensor,
    positions: torch.Tensor,
) -> None:
    """等价于 JIT 的 `fused_norm_rope_inplace`：无权重 RMSNorm + 末维 RoPE，原地修改 kv。"""
    from sglang.kernels.ops.attention.dsv4.rope import apply_rotary_emb_triton

    rope_dim = 2 * freq_cis.shape[-1]
    normed = _rms_norm_weightless(kv, float(eps))
    if weight is not None:
        normed = normed * weight.to(normed.dtype)
    kv.copy_(normed)
    apply_rotary_emb_triton(kv[..., -rope_dim:], freq_cis, positions=positions)


@_timed('fused_k_norm_rope_store_musa')
def fused_k_norm_rope_store_musa(
    kv: torch.Tensor,
    kv_weight: torch.Tensor,
    eps: float,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    out_loc: torch.Tensor,
    kvcache: torch.Tensor,
    page_size: int,
    layout,
    q=None,
) -> None:
    """等价于 JIT 的 `fused_k_norm_rope_flashmla`（V4 布局）：
    **带 weight** 的 RMSNorm + 末 64 维 RoPE + 写入分页 cache。

    JIT 源码 `main_norm_rope.cuh` 的 K 内核会 `weight_vec.load(params.kv_weight, ...)` 并乘上，
    所以这里不能像 Q 侧那样省掉 weight。
    """
    from sglang.kernels.ops.attention.dsv4.rope import apply_rotary_emb_triton
    from sglang.kernels.ops.kvcache.qfnmx_store_v4 import store_v4
    from sglang.kernels.ops.kvcache.triton_store_cache import triton_fused_store_flashmla

    assert q is None, "MUSA path does not fuse query rope into the K store"
    if __import__("os").environ.get("XTS_KSTORE_FUSED", __import__("os").environ.get("QFNMX_KSTORE_FUSED", "1")) == "1":
        # J235：1 个 Triton kernel 完成 norm+rope+fp8 量化+写 cache（原路径 ~10 次 launch）
        from sglang.kernels.ops.kvcache.qfnmx_kstore_fused import k_norm_rope_store

        k_norm_rope_store(kv, kv_weight, float(eps), freqs_cis, positions,
                          kvcache, out_loc, int(page_size))
        return
    v = kv.to(torch.float32)
    var = v.pow(2).mean(dim=-1, keepdim=True)
    normed = (v * torch.rsqrt(var + float(eps))).to(kv.dtype)
    normed = normed * kv_weight.to(normed.dtype)

    rope_dim = 2 * freqs_cis.shape[-1]
    apply_rotary_emb_triton(normed[..., -rope_dim:], freqs_cis, positions=positions)
    if __import__("os").environ.get("QFNMX_STORE_UPSTREAM", "0") == "1":
        # 用 qsa 自带的 Triton 分块布局写入（在 MUSA 上实测可运行）：
        # block = [page_size*576 数据][page_size*8 scale][page_size 填充]
        triton_fused_store_flashmla(normed, kvcache, out_loc, page_size)
    else:
        store_v4(normed, kvcache, out_loc, page_size)


def _hot_env(name: str, default: str = "") -> str:
    """J401：先读 /h/probe/xts_env（per-call 热读），再退回进程环境。

    原来 `XTS_MLA_IDX_DEBUG` 只查 os.environ，而 scheduler 不继承命令行 env ⇒ 永远读不到。
    """
    try:
        with open("/h/probe/xts_env") as f:
            for line in f:
                k, _, v = line.strip().partition("=")
                if k == name:
                    return v
    except Exception:
        pass
    return os.environ.get(name, default)


@_timed('flash_mla_sparse_fwd_musa')
def flash_mla_sparse_fwd_musa(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: int,
    attn_sink: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
):
    """用 vLLM 的可移植 Triton 稀疏 MLA 内核替换 FlashMLA 的 prefill 调用。

    契约与 `flash_mla_interface.flash_mla_sparse_fwd` 一致：
      q: [T, H, D]（或 [T, 1, H, D]）；kv: [N, ...] 摊平成 [N, D]；indices: [T, 1, C] 或 [T, C]
      topk_length: [T]；返回 (o, max_logits, lse)，后两者这里给 None。
    """
    sys.path.insert(0, "/h/shim")
    from vllm.v1.attention.backends.mla.sparse_mla_kernels import (
        accumulate_indexed_sparse_mla_attention_chunk,
        finish_sparse_mla_attention_with_sink,
    )

    if q.dim() == 4:
        assert q.shape[1] == 1
        q = q[:, 0]
    kv_flat = kv.reshape(-1, kv.shape[-1])
    idx = indices[:, 0] if indices.dim() == 3 else indices
    # J269/J271：indexer 会给出**越界垃圾索引**（实测 0x3E000000 = 0.125f 的位型），
    # 而 Triton kernel 只有 `kv_index >= 0`、没有上界检查 ⇒ 越界访存。
    # 这里**无条件**用 GPU 端 where 把越界项改成 -1（kernel 会安全跳过），不做 host 同步：
    #   idx ∈ [0, rows)  → 保留
    #   其它（负数、越界）→ 负数本来就会被跳过，越界项一律视为无效
    T, H, D = q.shape
    _rows = kv_flat.shape[0]
    idx = torch.where((idx >= 0) & (idx < _rows), idx, torch.full_like(idx, -1))
    if _hot_env("XTS_MLA_IDX_STATS") == "1":
        # J401：期权 2 需要的第一个事实 —— 候选索引到底是什么访问模式。
        # 打印：rows(工作区行数)、每 token 的候选是否升序、相邻间距分布、被用到的唯一行数与重复度。
        _n_stat = getattr(flash_mla_sparse_fwd_musa, "_stat_n", 0) + 1
        flash_mla_sparse_fwd_musa._stat_n = _n_stat
        _ts = getattr(flash_mla_sparse_fwd_musa, "_stat_ts", None)
        if _ts is None:
            _ts = set()
            flash_mla_sparse_fwd_musa._stat_ts = _ts
        _big = int(idx.shape[0]) >= 1024
        if _n_stat <= 2 or _n_stat % 200 == 0 or (_big and int(idx.shape[0]) not in _ts):
            if _big:
                _ts.add(int(idx.shape[0]))
            with torch.no_grad():
                v = idx.to(torch.int64)
                vp = (v[:, 1:] >= 0) & (v[:, :-1] >= 0)
                dd = (v[:, 1:] - v[:, :-1])[vp]
                inc = ((dd > 0).float().mean().item() if dd.numel() else float("nan"))
                eq = ((dd == 0).float().mean().item() if dd.numel() else float("nan"))
                gaps = dd[dd > 0].float()
                used = torch.unique(v[v >= 0]).numel()
                nz = int((v >= 0).sum())
                gstr = (f"gap_mean={gaps.mean().item():.1f} gap_p50={gaps.median().item():.0f} "
                        f"gap_p95={gaps.quantile(0.95).item():.0f}") if gaps.numel() else "gap=n/a"
                print(f"[mla-idx-stats] call={_n_stat} T={v.shape[0]} C={v.shape[1]} rows={_rows} "
                      f"kv_dtype={kv_flat.dtype} kv_contig={kv_flat.is_contiguous()} "
                      f"kv_stride={kv_flat.stride(0)} q_dtype={q.dtype} "
                      f"n_valid={nz} sorted_frac={inc:.4f} dup_frac={eq:.4f} {gstr} "
                      f"unique_used={used} reuse={nz / max(used, 1):.1f}x", flush=True)

    if _hot_env("XTS_MLA_IDX_DEBUG") == "1":
        _n = _rows
        _debug_seen = getattr(flash_mla_sparse_fwd_musa, "_seen", 0) + 1
        flash_mla_sparse_fwd_musa._seen = _debug_seen
        if _debug_seen <= 5 or _debug_seen % 200 == 0:
            _lens = topk_length if topk_length is not None else None
            print(f"[mla-idx] call={_debug_seen} T={int(idx.shape[0])} C={idx.shape[1]} rows={_n} "
                  f"valid={int((idx >= 0).sum())}", flush=True)

    max_score = torch.full((T, H), float("-inf"), dtype=torch.float32, device=q.device)
    denom = torch.zeros((T, H), dtype=torch.float32, device=q.device)
    # J391：kernel 会写满整个 acc（dim_mask 对 D=512 全真），且首轮 previous_weight=exp(-inf-s)=0
    # 会把读入的垃圾乘掉 ⇒ 不需要 torch.zeros 的 1.07 GB 零填充。
    _fused_epi = os.environ.get("XTS_MLA_FUSED_EPI", "1") == "1"
    acc = (torch.empty((T, H, D), dtype=torch.float32, device=q.device)
           if _fused_epi else torch.zeros((T, H, D), dtype=torch.float32, device=q.device))

    accumulate_indexed_sparse_mla_attention_chunk(
        q, kv_flat, idx.to(torch.int32), topk_length.to(torch.int32),
        float(sm_scale), max_score, denom, acc, 0,
    )

    out = torch.empty((T, H, d_v), dtype=q.dtype, device=q.device)
    if attn_sink is not None:
        finish_sparse_mla_attention_with_sink(max_score, denom, acc, attn_sink, out)
    elif _fused_epi:
        _mla_epilogue_kernel[(T, H)](
            acc, denom, out, H, D, d_v, triton.next_power_of_2(d_v),
            num_warps=4,
        )
    else:
        res = acc / denom.unsqueeze(-1).clamp_min(1e-30)
        out.copy_(res[..., :d_v].to(q.dtype))
    return out, None, None


@triton.jit
def _mla_epilogue_kernel(acc_ptr, den_ptr, out_ptr,
                         H, D: tl.constexpr, D_OUT: tl.constexpr, BLOCK: tl.constexpr):
    """J391：把 `acc / denom` + `.to(dtype)` + 跨步 `copy_` 融成**一趟**写。

    原来每层：
      res = acc / denom.unsqueeze(-1)      # 新分配 1.07 GB + 读 1.07 + 写 1.07
      out.copy_(res[..., :d_v].to(q.dtype)) # 跨步读 1.07 + 写 0.5
    实测这些 torch 操作比 kernel 本身还贵（165 ms/层 vs kernel 51 ms，见 JOURNAL J390）。
    这里直接 out[t,h,d] = acc[t,h,d] / max(denom[t,h], 1e-30)，只读 acc 一次、只写 out 一次。
    """
    t = tl.program_id(0)
    h = tl.program_id(1)
    d = tl.arange(0, BLOCK)
    m = d < D_OUT
    row = acc_ptr + (t * H + h) * D
    a = tl.load(row + d, mask=m, other=0.0)
    den = tl.load(den_ptr + t * H + h)
    o = a / tl.maximum(den, 1e-30)
    tl.store(out_ptr + (t * H + h) * D_OUT + d, o.to(tl.bfloat16), mask=m)


_MLA_DEBUG_DONE = [False]
_KVDBG_DEC = [False]
_PAGE_SIZE = int(os.environ.get("QFNMX_KV_PAGE_SIZE", "256"))


@_timed('flash_mla_with_kvcache_musa')
def flash_mla_with_kvcache_musa(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    head_dim_v: int,
    block_table=None,
    cache_seqlens=None,
    tile_scheduler_metadata=None,
    softmax_scale: float = 1.0,
    is_fp8_kvcache: bool = True,
    indices=None,
    topk_length=None,
    attn_sink=None,
    extra_k_cache=None,
    extra_indices_in_kvcache=None,
    extra_topk_length=None,
    **_ignored,
):
    """用 vLLM 的可移植 Triton 稀疏 MLA 解码内核替换 FlashMLA 的 decode 调用。

    V4 布局（448B fp8 + 64×bf16 + 8B e8m0）与内核假设完全一致；
    主 cache 与 extra cache 两段各自累加进同一个在线 softmax 状态，最后按 sink 收尾。
    """
    import sys as _sys

    _sys.path.insert(0, "/h/shim")
    from vllm.v1.attention.backends.mla.sparse_mla_kernels import (
        finish_sparse_mla_attention_with_sink as _finish,
    )
    from sglang.kernels.ops.attention.dsv4.qfnmx_interleaved_mla import (
        accumulate_interleaved_decode as _acc,
    )

    if q.dim() == 4:
        assert q.shape[1] == 1
        q = q[:, 0]
    T, H, D = q.shape
    assert D == 512, f"expect 512 q dim, got {D}"

    max_score = torch.full((T, H), float("-inf"), dtype=torch.float32, device=q.device)
    denom = torch.zeros((T, H), dtype=torch.float32, device=q.device)
    acc = torch.zeros((T, H, D), dtype=torch.float32, device=q.device)

    def _slots(idx):
        if idx.dim() == 3:
            assert idx.shape[1] == 1
            idx = idx[:, 0]
        return idx.to(torch.int32)

    block_size = 1
    # block_size 由 cache 布局决定：k_cache 形状 [num_blocks, block_stride]，每 block 含 page_size 个 token
    page_size = getattr(k_cache, "shape", [0, 0])[0] and 1 or 1

    if os.environ.get("QFNMX_KV_DEBUG") == "1" and not _KVDBG_DEC[0]:
        _KVDBG_DEC[0] = True
        print(
            f"[kvdbg dec] shape={tuple(k_cache.shape)} stride={k_cache.stride()} "
            f"dt={k_cache.dtype} page={_PAGE_SIZE} "
            f"idx={indices[:6].tolist() if indices is not None else None}",
            flush=True,
        )
    if k_cache.dtype != torch.uint8:
        k_cache = k_cache.view(torch.uint8)
    if extra_k_cache is not None and extra_k_cache.dtype != torch.uint8:
        extra_k_cache = extra_k_cache.view(torch.uint8)

    slots = _slots(indices)
    lens = topk_length.to(torch.int32) if topk_length is not None else torch.full(
        (T,), slots.shape[1], dtype=torch.int32, device=q.device
    )
    if os.environ.get("QFNMX_MLA_DEBUG") == "1" and not _MLA_DEBUG_DONE[0]:
        _MLA_DEBUG_DONE[0] = True
        print(
            f"[qfnmx-mla-dec] q={tuple(q.shape)} slots={tuple(slots.shape)} "
            f"lens={lens[:4].tolist()} kcache={tuple(k_cache.shape)} dt={k_cache.dtype} "
            f"slot_min={int(slots.min())} slot_max={int(slots.max())} "
            f"extra={extra_k_cache is not None} sink={attn_sink is not None}",
            flush=True,
        )
    _acc(q, k_cache, slots, lens, _PAGE_SIZE, float(softmax_scale), max_score, denom, acc, 0, 2)

    if extra_k_cache is not None and extra_indices_in_kvcache is not None:
        e_slots = _slots(extra_indices_in_kvcache)
        e_lens = (
            extra_topk_length.to(torch.int32)
            if extra_topk_length is not None
            else torch.full((T,), e_slots.shape[1], dtype=torch.int32, device=q.device)
        )
        _acc(q, extra_k_cache, e_slots, e_lens, _PAGE_SIZE, float(softmax_scale), max_score, denom, acc, 0, 2)

    out = torch.empty((T, H, head_dim_v), dtype=q.dtype, device=q.device)
    if attn_sink is not None:
        _finish(max_score, denom, acc, attn_sink, out)
    else:
        out.copy_((acc / denom.unsqueeze(-1).clamp_min(1e-30))[..., :head_dim_v].to(q.dtype))
    return (out.unsqueeze(1), None, None)
