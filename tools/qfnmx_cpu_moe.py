"""qfnmx CPU MoE：权重常驻宿主内存，融合 dequant 后就地做 GEMM（不物化 bf16 全量）。

设计要点（对齐 xiaotu-llm 的"融合 dequant + GEMM"）：
- 专家权重保持 checkpoint 原样（fp4 打包 uint8 或 fp8），只有"当前 token 命中的专家"才反量化；
- 每个 (layer, expert) 的 bf16 副本进入 LRU 缓存（可用 QFNMX_CPU_MOE_CACHE_GB 限制），
  缓存命中时只剩 matvec；
- 线程数由 torch.set_num_threads 控制（实测 64 最优，见 JOURNAL J158）。

对外只暴露 `cpu_moe_forward(layer, hidden_states, topk_output)`。
"""
from __future__ import annotations

import os
import threading
from collections import OrderedDict
from typing import Optional

import torch

_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
_LUT = torch.cat([_E2M1, -_E2M1])
_GROUP = 32

_CACHE: "OrderedDict[tuple, torch.Tensor]" = OrderedDict()
_CACHE_BYTES = 0
_LOCK = threading.Lock()


def _cache_limit() -> int:
    gb = float(os.environ.get("QFNMX_CPU_MOE_CACHE_GB", "64"))
    return int(gb * (1 << 30))


def _lut_device() -> torch.Tensor:
    return _LUT


def dequant_fp4(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """[rows, cols/2] uint8 + [rows, cols/32] e8m0 → [rows, cols] bf16（融合式，单趟）。"""
    rows, half = weight.shape
    b = weight.view(torch.uint8)
    lo = (_LUT.long()[b & 0x0F] if False else None)  # 占位，实际走下面
    lut = _lut_device()
    lo_v = lut[(b & 0x0F).long()]
    hi_v = lut[(b >> 4).long()]
    out = torch.empty(rows, half * 2, dtype=torch.float32)
    out[:, 0::2] = lo_v
    out[:, 1::2] = hi_v
    sc = torch.pow(2.0, scale.view(torch.uint8).to(torch.float32) - 127.0)
    out = out.view(rows, -1, _GROUP) * sc.unsqueeze(-1)
    return out.view(rows, half * 2).to(torch.bfloat16)


def _materialize(weight: torch.Tensor, scale: Optional[torch.Tensor]) -> torch.Tensor:
    """把 [rows, cols] 的量化权重变成 bf16。"""
    if weight.dtype == torch.bfloat16 or weight.dtype == torch.float16:
        return weight
    if weight.dtype == torch.float8_e4m3fn or weight.dtype == torch.float8_e5m2:
        w = weight.to(torch.bfloat16)
        if scale is not None:
            # block scale: [rows, cols/128] 或 [rows, cols/32]
            g = weight.shape[1] // scale.shape[1]
            w = (w.view(rows := weight.shape[0], -1, g) * scale.to(torch.bfloat16).unsqueeze(-1)).view(rows, weight.shape[1])
        return w
    if weight.dtype == torch.uint8:  # fp4 打包
        assert scale is not None, "fp4 experts need scales"
        return dequant_fp4(weight, scale)
    return weight.to(torch.bfloat16)


def _get_expert(layer, layer_id: int, e: int) -> tuple[torch.Tensor, torch.Tensor]:
    """取某专家 (w13, w2) 的 bf16 版本（带 LRU 缓存）。"""
    key = (layer_id, e)
    with _LOCK:
        hit = _CACHE.get(key)
        if hit is not None:
            _CACHE.move_to_end(key)
            return hit
    w13 = layer.w13_weight[e]
    w2 = layer.w2_weight[e]
    s13 = getattr(layer, "w13_weight_scale_inv", None)
    s2 = getattr(layer, "w2_weight_scale_inv", None)
    w13 = _materialize(w13.detach(), s13[e].detach() if s13 is not None else None)
    w2 = _materialize(w2.detach(), s2[e].detach() if s2 is not None else None)
    with _LOCK:
        global _CACHE_BYTES
        _CACHE[key] = (w13, w2)
        _CACHE_BYTES += w13.numel() * 2 + w2.numel() * 2
        limit = _cache_limit()
        while _CACHE_BYTES > limit and len(_CACHE) > 1:
            _, (a, b) = _CACHE.popitem(last=False)
            _CACHE_BYTES -= a.numel() * 2 + b.numel() * 2
    return w13, w2


def cpu_moe_forward(layer, hidden_states: torch.Tensor, topk_output):
    """混合解码的 CPU 专家计算：路由在 GPU 上算好，本函数把命中的专家在 CPU 上算完。"""
    device = hidden_states.device
    topk_ids = topk_output.topk_ids          # [T, K] int32
    topk_w = topk_output.topk_weights        # [T, K] float

    x = hidden_states.reshape(-1, hidden_states.shape[-1])
    T, H = x.shape
    ids = topk_ids.to("cpu", non_blocking=False).to(torch.long)
    wts = topk_w.to("cpu", non_blocking=False).to(torch.float32)
    xc = x.to("cpu", non_blocking=False).to(torch.bfloat16)

    K = ids.shape[1]
    out = torch.zeros(T, H, dtype=torch.float32)

    layer_id = int(getattr(layer, "layer_id", -1))
    flat_ids = ids.reshape(-1)
    flat_w = wts.reshape(-1)
    for e in torch.unique(flat_ids).tolist():
        if e < 0:
            continue
        sel = (flat_ids == e).nonzero().flatten()
        tok = sel // K
        w13, w2 = _get_expert(layer, layer_id, e)
        xi = xc[tok]                                  # [n, H]
        g = xi @ w13[: w13.shape[0] // 2].T
        u = xi @ w13[w13.shape[0] // 2 :].T
        act = torch.nn.functional.silu(g) * u         # [n, I]
        y = act @ w2.T                                # [n, H]
        out.index_add_(0, tok, y.float() * flat_w[sel].unsqueeze(-1))

    return out.to(device, non_blocking=False).to(hidden_states.dtype)
