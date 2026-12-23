"""Hybrid CPU/GPU MoE runtime for DeepSeek-V4.1-Flash (ds41f) on MUSA S5000.

Public API:
  - ``cpu_moe_forward(layer, hidden_states, topk_output)``
  - ``cpu_moe_forward_with_shared(layer, moe_obj, hidden_states, topk_output)``
  - ``dequant_fp4(weight, scale)``
  - ``arm_cpu_engine()`` (invoked automatically after Scheduler.init_all_cuda_graphs)

Optional deployment environment variables (only these 5):
  - ``XTS_CPU_MOE_THREADS`` (default ``64``): PyTorch CPU fallback thread count.
  - ``XTS_PIN_WEIGHTS_GB`` (default ``300``): host pinned weight budget in GiB (0 disables).
  - ``XTS_HOT_EXPERTS_TABLE`` (default ``""``): optional offline ``.xtup`` static seed table.
  - ``XTS_HOT_EXPERTS_BUDGET`` (default ``1280``): total slot budget when a table is set.
  - ``XTS_HOT_EXPERTS_PER_LAYER`` (default ``32``): dynamic hot-pool slots/layer without table.
"""
from __future__ import annotations

import builtins as _bi
import os
import threading
import time
from collections import OrderedDict
from typing import Optional

import torch
import triton
import triton.language as tl

# Hardwired Milestone D optimal parameters (MTT S5000 80 GiB).
_SCALE_PIN_CACHE_BYTES_LIMIT = 24 * (1 << 30)  # compact uint8 E8M0 pinned scale cache
_CPU_MOE_CACHE_BYTES_LIMIT = 64 * (1 << 30)    # torch CPU fallback LRU limit
_PREFILL_GPU_MIN_TOKENS = 64                   # >=64 tokens dispatch to GPU bulk prefill
_GPU_PREFILL_CHUNK = 64                        # experts per DMA/BMM chunk
_GPU_PREFILL_DEPTH = 2                         # double-buffered DMA pipeline depth
_DENSE_MIN_T = 4096                            # promote all experts when T >= 4096
_TAIL_DENSE_MIN_HITS = 256                     # promote tail layers when hits >= 256
_ENGINE_MAX_BS = 64                            # decode-only xiaotu_moe scratch cap
_HOT_MAX_T = 32                                # hot-expert pool max tokens/step
_HOT_WINDOW = 64                               # dynamic pool swap window (steps)
_HOT_MAX_GPU_T1 = 6                            # per-step GPU hit cap at T=1
_HOT_MAX_GPU_TN = 24                           # per-step GPU hit cap at T>1
_SWIGLU_LIMIT_DEFAULT = 10.0                   # default SwiGLU clamp limit


def _configure_threads() -> int:
    n = int(os.environ.get("XTS_CPU_MOE_THREADS", "64") or 64)
    if n > 0:
        torch.set_num_threads(n)
    return n


_configure_threads()

_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
_LUT = torch.cat([_E2M1, -_E2M1])
_GROUP = 32

_WEIGHT_PIN: "OrderedDict[tuple, torch.Tensor]" = OrderedDict()
_WEIGHT_PIN_BYTES = 0
_SCALE_PIN_CACHE: "OrderedDict[tuple, torch.Tensor]" = OrderedDict()
_SCALE_PIN_CACHE_BYTES = 0
_CACHE: "OrderedDict[tuple, tuple[torch.Tensor, torch.Tensor]]" = OrderedDict()
_CACHE_BYTES = 0
_LOCK = threading.Lock()
_LUT_CACHE: dict[str, torch.Tensor] = {}

_BULK = {"stage": None, "gpu": None}
_DBUF = {
    "key": None,
    "depth": _GPU_PREFILL_DEPTH,
    "cap": 0,
    "scap": 0,
    "stream": None,
    "gpus": None,
    "sbufs": None,
    "dma": None,
    "comp": None,
    "comp_recorded": [],
    "k": 0,
}
_PF_LAYERS: dict[int, object] = _bi.__dict__.setdefault("_QFNMX_PF_LAYERS", {})
_PF_CHUNKS: dict = _bi.__dict__.setdefault("_XTS_PF_CHUNKS", {})
_BMM = {"key": None, "n": 0, "w13": None, "w2": None, "cap": 512, "idx": None}
_EXP = {"key": None, "w13": None, "w2": None, "gn": 0}
_FP8_LUT: dict[str, torch.Tensor] = {}
_FP8_KOFF = 16
_FP8_NIB = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
_BMM_FP8_MODE: dict[str, Optional[str]] = {"m": None}
_FP8_OK = {"v": True}
_ROWIDX = {"src": None, "dev": None, "n": 0, "key": None}
_WALL = {"moe": 0.0, "n": 0, "t0": 0.0}

_ENGINES: dict[int, object] = {}
_ENGINE_FAILED: set[int] = set()
_ENGINE_ARMED = False
_CONV: dict[tuple[int, int, int], dict[str, torch.Tensor]] = {}
_HOT_POOLS: dict[int, object] = {}
_HOT_TABLE_PLAN: Optional[dict] = None
_DRAFT_GPU_POOLS: dict[int, object] = {}
_GRAPH_BREAK_MOE = None
_GRAPH_BREAK_INIT = False
_GRAPH_BREAK_MOE_SHARED = None
_GRAPH_BREAK_SHARED_INIT = False


def arm_cpu_engine() -> None:
    """Enable xiaotu_moe CPU engine after startup profiling and graph capture finish."""
    global _ENGINE_ARMED
    _ENGINE_ARMED = True


def _engine_enabled() -> bool:
    if not _ENGINE_ARMED:
        return False
    if hasattr(torch, "musa") and hasattr(torch.musa, "is_current_stream_capturing"):
        try:
            if torch.musa.is_current_stream_capturing():
                return False
        except Exception:
            pass
    return True


def _pinned_weight_budget() -> int:
    gb = float(os.environ.get("XTS_PIN_WEIGHTS_GB", "300") or 0)
    return int(max(0.0, gb) * (1 << 30))


def _is_target_moe_layer(layer) -> bool:
    """True for target 40-layer ds41f routed MoE (E=384); False for draft/MTP (E=128)."""
    w = getattr(layer, "w13_weight", None)
    return w is not None and int(w.shape[0]) == 384


def _layer_key(layer) -> int:
    """Target layers keep 0..39; draft/other layers are isolated under 10000 + layer_id."""
    lid = getattr(layer, "layer_id", None)
    if isinstance(lid, int) and lid >= 0:
        return int(lid) if _is_target_moe_layer(layer) else (10000 + int(lid))
    return id(layer)


def _swiglu_limit(layer) -> float:
    return float(
        getattr(layer, "swiglu_clamp_limit", None)
        or getattr(layer, "swiglu_limit", None)
        or _SWIGLU_LIMIT_DEFAULT
    )


def _lut_device(device=None) -> torch.Tensor:
    if device is None:
        return _LUT
    key = str(device)
    hit = _LUT_CACHE.get(key)
    if hit is None:
        hit = _LUT.to(device)
        _LUT_CACHE[key] = hit
    return hit


def dequant_fp4(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """[rows, cols/2] uint8 + [rows, cols/32] e8m0 -> [rows, cols] bf16."""
    rows, half = weight.shape
    b = weight.view(torch.uint8)
    lut = _lut_device(weight.device)
    lo_v = lut[(b & 0x0F).long()]
    hi_v = lut[(b >> 4).long()]
    out = torch.empty(rows, half * 2, dtype=torch.float32, device=weight.device)
    out[:, 0::2] = lo_v
    out[:, 1::2] = hi_v
    sc = torch.pow(2.0, scale.view(torch.uint8).to(torch.float32) - 127.0)
    out = out.view(rows, -1, _GROUP) * sc.unsqueeze(-1)
    return out.view(rows, half * 2).to(torch.bfloat16)


def _scale_to_u8(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Convert E8M0 scale storage (uint8 / float32 2^(e-127) / int32) to uint8 [rows, cols/32]."""
    expected = (weight.shape[-1] * 2) // 32
    if scale.dtype == torch.float32 and scale.shape[-1] == expected:
        return ((scale.contiguous().view(torch.int32) >> 23) & 0xFF).to(torch.uint8).contiguous()
    su = scale.view(torch.uint8)
    if su.shape[-1] == expected:
        return su.contiguous()
    if su.shape[-1] == expected * 4:
        return su.view(scale.shape[0], expected, 4)[..., 0].contiguous()
    raise RuntimeError(
        f"scale shape {tuple(scale.shape)} (u8 {tuple(su.shape)}) != expected cols {expected}"
    )


def _pinned_weight(layer, which: str) -> Optional[torch.Tensor]:
    """Pin a layer's full packed weight once so DMA reads directly from pinned RAM.

    Replaces the pageable Parameter/tensor (and any HotExpertPool CPU view) in-place
    when within budget so we do not hold a duplicate ~270 GiB host copy.
    """
    global _WEIGHT_PIN_BYTES
    limit = _pinned_weight_budget()
    if limit <= 0:
        return None
    lid = _layer_key(layer)
    key = (lid, str(which))
    hit = _WEIGHT_PIN.get(key)
    if hit is not None:
        _WEIGHT_PIN.move_to_end(key)
        return hit
    attr = "w13_weight" if which == "w13" else "w2_weight"
    src = getattr(layer, attr)
    nbytes = int(src.numel() * src.element_size())
    if src.is_pinned():
        pinned = src.detach()
    else:
        try:
            pinned = src.detach().pin_memory()
        except Exception as exc:  # noqa: BLE001
            print(f"[pin-weight] {which} failed: {type(exc).__name__}: {str(exc)[:80]}", flush=True)
            return None
        if _WEIGHT_PIN_BYTES + nbytes <= limit:
            if isinstance(src, torch.nn.Parameter):
                src.data = pinned
            else:
                setattr(layer, attr, pinned)
            hp = _HOT_POOLS.get(lid)
            if hp is not None:
                hp_attr = "w13_cpu" if which == "w13" else "w2_cpu"
                if hasattr(hp, hp_attr):
                    setattr(hp, hp_attr, pinned.view(torch.uint8))
    _WEIGHT_PIN[key] = pinned
    _WEIGHT_PIN_BYTES += nbytes
    while _WEIGHT_PIN_BYTES > limit and len(_WEIGHT_PIN) > 1:
        _, old = _WEIGHT_PIN.popitem(last=False)
        _WEIGHT_PIN_BYTES -= int(old.numel() * old.element_size())
    return pinned


def _pinned_scale_u8(layer, which: str) -> torch.Tensor:
    """Cache full-layer scales in compact uint8 pinned form for async DMA."""
    global _SCALE_PIN_CACHE_BYTES
    weight = getattr(layer, "w13_weight" if which == "w13" else "w2_weight")
    scale = getattr(layer, "w13_weight_scale_inv" if which == "w13" else "w2_weight_scale_inv")
    key = (_layer_key(layer), str(which), int(scale.data_ptr()), tuple(scale.shape), str(scale.dtype))
    hit = _SCALE_PIN_CACHE.get(key)
    if hit is not None:
        _SCALE_PIN_CACHE.move_to_end(key)
        return hit
    compact = _scale_to_u8(
        weight.reshape(-1, weight.shape[-1]),
        scale.reshape(-1, scale.shape[-1]),
    ).view(weight.shape[0], weight.shape[1], -1)
    pinned = compact.pin_memory()
    _SCALE_PIN_CACHE[key] = pinned
    _SCALE_PIN_CACHE_BYTES += int(pinned.numel() * pinned.element_size())
    while _SCALE_PIN_CACHE_BYTES > _SCALE_PIN_CACHE_BYTES_LIMIT and len(_SCALE_PIN_CACHE) > 1:
        _, old = _SCALE_PIN_CACHE.popitem(last=False)
        _SCALE_PIN_CACHE_BYTES -= int(old.numel() * old.element_size())
    return pinned


def _materialize(weight: torch.Tensor, scale: Optional[torch.Tensor]) -> torch.Tensor:
    """Convert bf16/fp16/fp8/packed-fp4 expert weights to bf16."""
    if weight.dtype in (torch.bfloat16, torch.float16):
        return weight
    if weight.dtype in (torch.float8_e4m3fn, torch.float8_e5m2, torch.float8_e4m3fnuz):
        w = weight.to(torch.bfloat16)
        if scale is not None:
            g = weight.shape[1] // scale.shape[1]
            rows = weight.shape[0]
            w = (w.view(rows, -1, g) * scale.to(torch.bfloat16).unsqueeze(-1)).view(rows, weight.shape[1])
        return w
    if weight.dtype in (torch.uint8, torch.int8, torch.uint32, torch.int32, torch.int16, torch.uint16):
        assert scale is not None, "fp4 experts need scales"
        w8 = weight.view(torch.uint8)
        if w8.shape[-1] * 2 != scale.shape[-1] * 32:
            raise RuntimeError(
                f"fp4 weight shape {tuple(weight.shape)} mismatches scale {tuple(scale.shape)}"
            )
        s8 = _scale_to_u8(weight, scale)
        if weight.device.type != "cpu":
            from sglang.srt.layers.moe.qfnmx_fp4_dequant import dequant_fp4_bf16

            return dequant_fp4_bf16(w8, s8)
        return dequant_fp4(w8, s8)
    return weight.to(torch.bfloat16)


def _get_expert(layer, layer_id: int, e: int) -> tuple[torch.Tensor, torch.Tensor]:
    key = (layer_id, e)
    with _LOCK:
        hit = _CACHE.get(key)
        if hit is not None:
            _CACHE.move_to_end(key)
            return hit
    s13 = getattr(layer, "w13_weight_scale_inv", None)
    s2 = getattr(layer, "w2_weight_scale_inv", None)
    w13 = _materialize(layer.w13_weight[e].detach(), s13[e].detach() if s13 is not None else None)
    w2 = _materialize(layer.w2_weight[e].detach(), s2[e].detach() if s2 is not None else None)
    with _LOCK:
        global _CACHE_BYTES
        _CACHE[key] = (w13, w2)
        _CACHE_BYTES += w13.numel() * 2 + w2.numel() * 2
        while _CACHE_BYTES > _CPU_MOE_CACHE_BYTES_LIMIT and len(_CACHE) > 1:
            _, (a, b) = _CACHE.popitem(last=False)
            _CACHE_BYTES -= a.numel() * 2 + b.numel() * 2
    return w13, w2


def _row_index(rows, dev):
    """Async pinned->device row index upload on the current compute stream."""
    n = len(rows)
    st = _ROWIDX
    if st["key"] != str(dev) or st["n"] < n:
        cap = max(n, st["n"] * 2, 128)
        st["src"] = torch.empty(cap, dtype=torch.long, pin_memory=True)
        st["dev"] = torch.empty(cap, dtype=torch.long, device=dev)
        st["n"] = cap
        st["key"] = str(dev)
    src = st["src"][:n]
    src.copy_(torch.tensor(rows, dtype=torch.long))
    dst = st["dev"][:n]
    dst.copy_(src, non_blocking=True)
    return dst


def _dbuf_state(device, nbytes: int, sbytes: int = 0) -> dict:
    """Grow-only double-buffered DMA pipeline state (weights + scales)."""
    depth = _GPU_PREFILL_DEPTH
    key = str(device)
    need = int(nbytes)
    sneed = int(sbytes)
    st = _DBUF
    if (
        st["key"] != key
        or st.get("depth") != depth
        or int(st.get("cap", 0)) < need
        or int(st.get("scap", 0)) < sneed
        or st["gpus"] is None
    ):
        same_dev = st["key"] == key
        cap = max(need, int(st.get("cap", 0)) if same_dev else 0)
        scap = max(sneed, int(st.get("scap", 0)) if same_dev else 0, 1)
        if same_dev:
            torch.musa.synchronize()
            _PF_CHUNKS.clear()
            st["gpus"] = None
            st["sbufs"] = None
            st["dma"] = None
            st["comp"] = None
            torch.musa.empty_cache()
        st.update(
            key=key,
            depth=depth,
            cap=cap,
            scap=scap,
            stream=st["stream"] if st["stream"] is not None else torch.musa.Stream(),
            gpus=[torch.empty(cap, dtype=torch.uint8, device=device) for _ in range(depth)],
            sbufs=[torch.empty(scap, dtype=torch.uint8, device=device) for _ in range(depth)],
            dma=[torch.musa.Event() for _ in range(depth)],
            comp=[torch.musa.Event() for _ in range(depth)],
            comp_recorded=[False] * depth,
            k=0,
        )
    return st


def _kick_next_chunks(device, cur_layer_id: int, chunk: int) -> None:
    """Prefetch the first chunk of layer cur_layer_id + 1 into _DBUF (layers 0..38)."""
    if cur_layer_id < 0 or cur_layer_id >= 39:
        return
    next_lid = cur_layer_id + 1
    next_layer = _PF_LAYERS.get(next_lid)
    if next_layer is None:
        return
    p13 = _pinned_weight(next_layer, "w13")
    p2 = _pinned_weight(next_layer, "w2")
    if p13 is None or p2 is None:
        return
    has_sc = getattr(next_layer, "w13_weight_scale_inv", None) is not None
    ps13 = _pinned_scale_u8(next_layer, "w13") if has_sc else None
    ps2 = _pinned_scale_u8(next_layer, "w2") if has_sc else None
    n_exp = int(p13.shape[0])
    lo, hi = 0, min(chunk, n_exp)
    if lo >= n_exp or (next_lid, lo, hi) in _PF_CHUNKS:
        return
    w13s = p13[lo:hi]
    w2s = p2[lo:hi]
    b13 = int(w13s.numel())
    b2 = int(w2s.numel())
    sb13 = int(ps13[lo:hi].numel()) if ps13 is not None else 0
    sb2 = int(ps2[lo:hi].numel()) if ps2 is not None else 0
    db = _dbuf_state(device, b13 + b2, sb13 + sb2)
    if len(_PF_CHUNKS) >= db["depth"] - 1:
        return
    slot = db["k"] % db["depth"]
    db["k"] += 1
    cst = db["stream"]
    gpu = db["gpus"][slot]
    g13 = gpu[:b13].view(w13s.dtype).view(w13s.shape)
    g2 = gpu[b13:b13 + b2].view(w2s.dtype).view(w2s.shape)
    s13_g = s2_g = None
    if ps13 is not None and ps2 is not None:
        sbuf = db["sbufs"][slot]
        s13_g = sbuf[:sb13].view(ps13.dtype).view(ps13[lo:hi].shape)
        s2_g = sbuf[sb13:sb13 + sb2].view(ps2.dtype).view(ps2[lo:hi].shape)
    with torch.musa.stream(cst):
        if db["comp_recorded"][slot]:
            cst.wait_event(db["comp"][slot])
        g13.copy_(w13s, non_blocking=True)
        g2.copy_(w2s, non_blocking=True)
        if s13_g is not None:
            s13_g.copy_(ps13[lo:hi], non_blocking=True)
            s2_g.copy_(ps2[lo:hi], non_blocking=True)
        db["dma"][slot].record(cst)
    _PF_CHUNKS[(next_lid, lo, hi)] = (slot, g13, g2, s13_g, s2_g)


def _bulk_buffers(nbytes: int, device):
    """Fallback staging buffers when XTS_PIN_WEIGHTS_GB=0."""
    stage = _BULK["stage"]
    if stage is None or stage.numel() < nbytes:
        if stage is not None:
            torch.musa.synchronize()
        try:
            stage = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
        except Exception:
            stage = torch.empty(nbytes, dtype=torch.uint8)
        _BULK["stage"] = stage
        _BULK["gpu"] = torch.empty(nbytes, dtype=torch.uint8, device=device)
    return _BULK["stage"], _BULK["gpu"]


def _bmm_buffers(device, n: int, H: int, I: int) -> dict:
    st = _BMM
    key = (str(device), n, H, I)
    if st["key"] != key:
        if st["key"] is not None:
            torch.musa.synchronize()
        st.update(
            key=key,
            n=n,
            w13=None,
            w2=None,
            idx=torch.zeros((n, st["cap"]), dtype=torch.long, device=device),
        )
    return st


@triton.jit
def _fused_quant_rows_fp8_kernel(
    X_ptr, Out8_ptr, Scale_ptr, N_rows, H: tl.constexpr, BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= N_rows:
        return
    base = X_ptr + row * H
    amax = 0.0
    for h0 in range(0, H, BLOCK_H):
        offs = h0 + tl.arange(0, BLOCK_H)
        m = offs < H
        x = tl.load(base + offs, mask=m, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(x), axis=0))
    sc = tl.maximum(amax / 448.0, 1e-6)
    tl.store(Scale_ptr + row, sc)
    out_base = Out8_ptr + row * H
    for h0 in range(0, H, BLOCK_H):
        offs = h0 + tl.arange(0, BLOCK_H)
        m = offs < H
        x = tl.load(base + offs, mask=m, other=0.0).to(tl.float32)
        q = tl.minimum(tl.maximum(x / sc, -448.0), 448.0)
        tl.store(out_base + offs, q.to(tl.float8e4nv), mask=m)


@triton.jit
def _fused_scale_silu_mul_quant_fp8_kernel(
    GU_ptr, Sx_ptr, Out8_ptr, Scale_ptr, N_rows, I: tl.constexpr,
    LIM: tl.constexpr, BLOCK_I: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= N_rows:
        return
    sx = tl.load(Sx_ptr + row).to(tl.float32)
    base = GU_ptr + row * (2 * I)
    amax = 0.0
    for i0 in range(0, I, BLOCK_I):
        offs = i0 + tl.arange(0, BLOCK_I)
        m = offs < I
        g = tl.load(base + offs, mask=m, other=0.0).to(tl.float32) * sx
        u = tl.load(base + I + offs, mask=m, other=0.0).to(tl.float32) * sx
        if LIM > 0.0:
            g = tl.minimum(g, LIM)
            u = tl.minimum(tl.maximum(u, -LIM), LIM)
        a = (g * tl.sigmoid(g)) * u
        amax = tl.maximum(amax, tl.max(tl.abs(a), axis=0))
    sc = tl.maximum(amax / 448.0, 1e-6)
    tl.store(Scale_ptr + row, sc)
    out_base = Out8_ptr + row * I
    for i0 in range(0, I, BLOCK_I):
        offs = i0 + tl.arange(0, BLOCK_I)
        m = offs < I
        g = tl.load(base + offs, mask=m, other=0.0).to(tl.float32) * sx
        u = tl.load(base + I + offs, mask=m, other=0.0).to(tl.float32) * sx
        if LIM > 0.0:
            g = tl.minimum(g, LIM)
            u = tl.minimum(tl.maximum(u, -LIM), LIM)
        a = (g * tl.sigmoid(g)) * u
        qa = tl.minimum(tl.maximum(a / sc, -448.0), 448.0)
        tl.store(out_base + offs, qa.to(tl.float8e4nv), mask=m)


def _quant_rows_fused(x: torch.Tensor):
    orig = x.shape[:-1]
    h = x.shape[-1]
    nr = x.numel() // h
    o8 = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
    sc = torch.empty(orig, dtype=torch.float32, device=x.device)
    _fused_quant_rows_fp8_kernel[(nr,)](
        x.reshape(nr, h).contiguous(), o8.reshape(nr, h), sc.reshape(nr), nr, h, 1024, num_warps=4
    )
    return o8, sc


def _scale_silu_mul_quant_fused(gu: torch.Tensor, sx: torch.Tensor, I: int, lim: float = 0.0):
    orig = gu.shape[:-1]
    nr = gu.numel() // (2 * I)
    o8 = torch.empty((*orig, I), dtype=torch.float8_e4m3fn, device=gu.device)
    sc = torch.empty(orig, dtype=torch.float32, device=gu.device)
    _fused_scale_silu_mul_quant_fp8_kernel[(nr,)](
        gu.reshape(nr, 2 * I).contiguous(), sx.reshape(nr).contiguous(),
        o8.reshape(nr, I), sc.reshape(nr), nr, I, float(lim), 1024, num_warps=4,
    )
    return o8, sc


def _swiglu_act(g: torch.Tensor, u: torch.Tensor, lim: float = 0.0) -> torch.Tensor:
    if lim > 0.0:
        g = g.clamp(max=lim)
        u = u.clamp(min=-lim, max=lim)
    return torch.nn.functional.silu(g) * u


def _fp8_lut(device) -> torch.Tensor:
    key = str(device)
    hit = _FP8_LUT.get(key)
    if hit is not None:
        return hit
    nib = torch.tensor(_FP8_NIB, dtype=torch.float32)
    rows = []
    for ki in range(33):
        vals = (nib * (2.0 ** (ki - _FP8_KOFF))).clamp(-448.0, 448.0)
        f8 = vals.to(torch.float8_e4m3fn).view(torch.uint8).to(torch.int64)
        b = torch.arange(256, dtype=torch.int64)
        rows.append((f8[(b >> 4) & 0xF] << 8) | f8[b & 0xF])
    lut = torch.stack(rows).to(torch.int32).to(device)
    _FP8_LUT[key] = lut
    return lut


@triton.jit
def _fp4_expand_kernel(p_ptr, s_ptr, lut_ptr, o16_ptr, K: tl.constexpr, BLOCK: tl.constexpr):
    """[rows, K/2] packed fp4 + [rows, K/32] e8m0 -> [rows, K] fp8."""
    row = tl.program_id(0)
    kb = tl.program_id(1)
    HB: tl.constexpr = K // 2
    off = kb * BLOCK + tl.arange(0, BLOCK)
    m = off < HB
    # Mask signed int8 checkpoint bytes to uint8 before LUT lookup.
    b = tl.load(p_ptr + row * HB + off, mask=m, other=0).to(tl.int32) & 0xFF
    sc = tl.load(s_ptr + row * (K // 32) + (off // 16), mask=m, other=127).to(tl.int32) & 0xFF
    ki = tl.minimum(tl.maximum(sc - 127 + 16, 0), 32)
    v = tl.load(lut_ptr + ki * 256 + b)
    tl.store(o16_ptr + row * HB + off, v.to(tl.uint16), mask=m)


def _exp_bufs(dev, gn: int, I: int, H: int) -> dict:
    """Grow-only FP8 expansion output buffers to avoid allocator churn."""
    st = _EXP
    key = (str(dev), int(I), int(H))
    if st["key"] != key:
        st.update(key=key, w13=None, w2=None, gn=0)
    if gn > st["gn"]:
        torch.musa.synchronize()
        st["w13"] = torch.empty(gn, 2 * I, H, dtype=torch.uint8, device=dev)
        st["w2"] = torch.empty(gn, H, I, dtype=torch.uint8, device=dev)
        st["gn"] = gn
    return st


def _expand_fp4_to_fp8(
    packed: torch.Tensor, scales: torch.Tensor, lut: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    e, n, kh = packed.shape
    k = kh * 2
    rows = e * n
    block = 1024
    _fp4_expand_kernel[(rows, triton.cdiv(k // 2, block))](
        packed.view(torch.uint8).reshape(rows, kh).contiguous(),
        scales.view(torch.uint8).reshape(rows, k // 32).contiguous(),
        lut,
        out.view(torch.uint16).reshape(rows, k // 2),
        k, block, num_warps=8,
    )
    return out.view(torch.float8_e4m3fn)


def _bmm_fp8(a: torch.Tensor, b: torch.Tensor, m: int, n: int) -> torch.Tensor:
    out = torch.empty((a.shape[0], m, n), dtype=torch.bfloat16, device=a.device)
    mode = _BMM_FP8_MODE["m"]
    if mode is None:
        for cand in ("out", "out_dtype", "cast"):
            try:
                if cand == "out":
                    torch.bmm(a, b, out=out)
                elif cand == "out_dtype":
                    torch.bmm(a, b, out_dtype=torch.bfloat16)
                else:
                    torch.bmm(a, b)
                _BMM_FP8_MODE["m"] = cand
                mode = cand
                print(f"[fp8-moe] bmm mode = {cand}", flush=True)
                break
            except (TypeError, RuntimeError):
                continue
        if mode is None:
            raise RuntimeError("fp8 bmm unavailable (out/out_dtype/cast failed)")
    if mode == "out":
        return torch.bmm(a, b, out=out)
    if mode == "out_dtype":
        return torch.bmm(a, b, out_dtype=torch.bfloat16)
    return torch.bmm(a, b).to(torch.bfloat16)


def _scatter_batch_merged(out, y, batch, order, flat_w, K) -> None:
    slots, rows = [], []
    tot = 0
    for j, (_, o0, cj) in enumerate(batch):
        slots.append(order[o0:o0 + cj])
        rows.append(y[j, :cj])
        tot += cj
    if tot == 0:
        return
    scat = torch.cat(slots, 0)
    out.index_add_(0, scat // K, torch.cat(rows, 0).float() * flat_w[scat].unsqueeze(-1))


def _bmm_compute_chunk(
    layer, xb, out, flat_w, K, order, offs_l, counts_l,
    group, lo, g13, g2, s13_g, s2_g, H, I, n_max, pre=None, preq=None,
) -> None:
    dev = xb.device
    st = _bmm_buffers(dev, n_max, H, I)
    cap = st["cap"]
    lim = _swiglu_limit(layer)

    tasks, big, big_full = [], [], []
    big_mm = s13_g is not None and s2_g is not None and _FP8_OK["v"]
    for e in group:
        c, o0 = counts_l[e], offs_l[e]
        if c > cap:
            if big_mm:
                big_full.append((e, o0, c))
            else:
                while c > 0:
                    n = min(c, cap)
                    big.append((e, o0, n))
                    o0 += n
                    c -= n
        elif c > 0:
            tasks.append((e, o0, c))

    batches = [tasks[b0:b0 + n_max] for b0 in range(0, len(tasks), n_max)]
    batches.extend([t] for t in big)
    for batch in batches:
        gn = len(batch)
        m_max = max(t[2] for t in batch)
        idx = st["idx"][:gn, :m_max]
        idx.zero_()
        for j, (_, o0, cj) in enumerate(batch):
            idx[j, :cj] = order[o0:o0 + cj] // K

        use_fp8 = s13_g is not None and s2_g is not None and _FP8_OK["v"]
        if preq is not None and use_fp8:
            idx_flat = idx.reshape(-1)
            if (H & 3) == 0:
                xg8_pre = preq[0].view(torch.int32).index_select(0, idx_flat).view(torch.float8_e4m3fn).view(gn, m_max, H)
            else:
                xg8_pre = preq[0].view(torch.uint8).index_select(0, idx_flat).view(torch.float8_e4m3fn).view(gn, m_max, H)
            sx_pre = preq[1].index_select(0, idx_flat).view(gn, m_max)
            xg = None
        else:
            xg = xb.index_select(0, idx.reshape(-1)).view(gn, m_max, H)
            xg8_pre = sx_pre = None

        pos = pre[0] if pre is not None else None
        rows = [(pos[e] if pos is not None else (e - lo)) for e, _, _ in batch]
        contiguous_rows = rows == list(range(rows[0], rows[0] + gn))
        if pre is not None:
            g13s, g2s, s13s, s2s = pre[1], pre[2], pre[3], pre[4]
            if not contiguous_rows:
                sel_rows = _row_index(rows, dev)
                g13s = g13s.index_select(0, sel_rows)
                g2s = g2s.index_select(0, sel_rows)
                if s13s is not None:
                    s13s = s13s.index_select(0, sel_rows)
                if s2s is not None:
                    s2s = s2s.index_select(0, sel_rows)
            elif rows[0] != 0:
                g13s = g13s[rows[0]:rows[-1] + 1]
                g2s = g2s[rows[0]:rows[-1] + 1]
                s13s = s13s[rows[0]:rows[-1] + 1] if s13s is not None else None
                s2s = s2s[rows[0]:rows[-1] + 1] if s2s is not None else None
        elif contiguous_rows:
            r0 = rows[0]
            g13s = g13[r0:r0 + gn]
            g2s = g2[r0:r0 + gn]
            s13s = s13_g[r0:r0 + gn] if s13_g is not None else None
            s2s = s2_g[r0:r0 + gn] if s2_g is not None else None
        else:
            sel = _row_index(rows, dev)
            g13s = g13.index_select(0, sel)
            g2s = g2.index_select(0, sel)
            s13s = s13_g.index_select(0, sel) if s13_g is not None else None
            s2s = s2_g.index_select(0, sel) if s2_g is not None else None

        def _compute_bf16():
            xg_b = xg if xg is not None else xb.index_select(0, idx.reshape(-1)).view(gn, m_max, H)
            if st["w13"] is None:
                st["w13"] = torch.empty((st["n"], H, 2 * I), dtype=torch.bfloat16, device=dev)
                st["w2"] = torch.empty((st["n"], I, H), dtype=torch.bfloat16, device=dev)
            w13_flat = _materialize(
                g13s.reshape(gn * 2 * I, -1),
                s13s.reshape(gn * 2 * I, -1) if s13s is not None else None,
            )
            st["w13"][:gn].copy_(w13_flat.view(gn, 2 * I, H).transpose(1, 2))
            w2_flat = _materialize(
                g2s.reshape(gn * H, -1),
                s2s.reshape(gn * H, -1) if s2s is not None else None,
            )
            st["w2"][:gn].copy_(w2_flat.view(gn, H, I).transpose(1, 2))
            gu = torch.bmm(xg_b, st["w13"][:gn])
            act = _swiglu_act(gu[..., :I], gu[..., I:], lim)
            return torch.bmm(act, st["w2"][:gn])

        if use_fp8 and s13s is not None and s2s is not None:
            try:
                lut = _fp8_lut(dev)
                eb = _exp_bufs(dev, gn, I, H)
                w13_f8 = _expand_fp4_to_fp8(g13s, s13s, lut, out=eb["w13"][:gn]).transpose(1, 2)
                w2_f8 = _expand_fp4_to_fp8(g2s, s2s, lut, out=eb["w2"][:gn]).transpose(1, 2)
                if xg8_pre is not None:
                    xg8, sx = xg8_pre, sx_pre
                else:
                    xg8, sx = _quant_rows_fused(xg)
                gu = _bmm_fp8(xg8, w13_f8, m_max, 2 * I)
                act8, sa = _scale_silu_mul_quant_fused(gu, sx, I, lim)
                y = _bmm_fp8(act8, w2_f8, m_max, H) * sa.unsqueeze(-1)
            except Exception as exc:  # noqa: BLE001
                _FP8_OK["v"] = False
                print(f"[fp8-moe] disabled after error: {type(exc).__name__}: {exc}", flush=True)
                y = _compute_bf16()
        else:
            y = _compute_bf16()

        _scatter_batch_merged(out, y, batch, order, flat_w, K)

    if big_full:
        lut = _fp8_lut(dev)
        eb = _exp_bufs(dev, 1, I, H)
        pos = pre[0] if pre is not None else None
        g13_src = pre[1] if pre is not None else g13
        g2_src = pre[2] if pre is not None else g2
        s13_src = pre[3] if pre is not None else s13_g
        s2_src = pre[4] if pre is not None else s2_g
        for e, o0, cj in big_full:
            r_idx = pos[e] if pos is not None else (e - lo)
            w13_2d = _expand_fp4_to_fp8(
                g13_src[r_idx:r_idx + 1], s13_src[r_idx:r_idx + 1], lut, out=eb["w13"][:1]
            )[0].t()
            w2_2d = _expand_fp4_to_fp8(
                g2_src[r_idx:r_idx + 1], s2_src[r_idx:r_idx + 1], lut, out=eb["w2"][:1]
            )[0].t()
            sel_tok = order[o0:o0 + cj]
            tok_ids = sel_tok // K
            if preq is not None:
                if (H & 3) == 0:
                    xg8 = preq[0].view(torch.int32).index_select(0, tok_ids).view(torch.float8_e4m3fn)
                else:
                    xg8 = preq[0].view(torch.uint8).index_select(0, tok_ids).view(torch.float8_e4m3fn)
                sx = preq[1].index_select(0, tok_ids)
            else:
                xg8, sx = _quant_rows_fused(xb.index_select(0, tok_ids))
            gu_out = torch.empty((cj, 2 * I), dtype=torch.bfloat16, device=dev)
            torch.mm(xg8, w13_2d, out=gu_out)
            act8, sa = _scale_silu_mul_quant_fused(gu_out, sx, I, lim)
            y_out = torch.empty((cj, H), dtype=torch.bfloat16, device=dev)
            torch.mm(act8, w2_2d, out=y_out)
            out.index_add_(0, tok_ids, (y_out * sa.unsqueeze(-1)).float() * flat_w[sel_tok].unsqueeze(-1))


def gpu_moe_forward_bulk(layer, hidden_states: torch.Tensor, topk_output) -> torch.Tensor:
    """Double-buffered pinned-DMA GPU FP8 MoE prefill with chunk prefetch & tail compaction."""
    device = hidden_states.device
    x = hidden_states.reshape(-1, hidden_states.shape[-1])
    T, H = x.shape
    I = int(layer.w2_weight.shape[-1]) * 2
    ids = topk_output.topk_ids.to(torch.long)
    wts = topk_output.topk_weights.to(torch.float32)
    K = ids.shape[1]
    flat_ids = ids.reshape(-1)
    flat_w = wts.reshape(-1)

    out = torch.zeros(T, H, dtype=torch.float32, device=device)
    lk = _layer_key(layer)
    xb = x.to(torch.bfloat16)
    n_experts = int(layer.w13_weight.shape[0])
    want_dense_all = T >= _DENSE_MIN_T
    chunk = _GPU_PREFILL_CHUNK
    bmm_n = chunk

    valid = (flat_ids >= 0) & (flat_ids < n_experts)
    fids = torch.where(valid, flat_ids, torch.full_like(flat_ids, n_experts))
    order = torch.argsort(fids, stable=True)
    counts = torch.bincount(fids, minlength=n_experts + 1)[:n_experts]
    offs = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
    counts_l = counts.tolist()
    offs_l = offs.tolist()
    experts = list(range(n_experts)) if want_dense_all else [e for e, c in enumerate(counts_l) if c > 0]

    _PF_LAYERS[lk] = layer
    promote_dense = not want_dense_all and len(experts) >= _TAIL_DENSE_MIN_HITS
    if promote_dense:
        experts = list(range(n_experts))
    is_dense_all = want_dense_all or promote_dense
    if not is_dense_all and _PF_CHUNKS:
        _PF_CHUNKS.clear()

    p13_full = _pinned_weight(layer, "w13")
    p2_full = _pinned_weight(layer, "w2")
    ps13_full = ps2_full = None
    if getattr(layer, "w13_weight_scale_inv", None) is not None:
        ps13_full = _pinned_scale_u8(layer, "w13")
        ps2_full = _pinned_scale_u8(layer, "w2")

    preq = _quant_rows_fused(xb) if _FP8_OK["v"] else None
    e0 = 0
    while e0 < len(experts):
        e1 = min(e0 + chunk, len(experts))
        group = experts[e0:e1]
        lo, hi = min(group), max(group) + 1

        active_slot = None
        compact_pre = None
        s13_g = s2_g = None
        stage = gpu = None
        w13_host = w2_host = s13_host = s2_host = None
        cached_s13 = cached_s2 = None
        b13 = b2 = 0

        pf_hit = _PF_CHUNKS.pop((lk, lo, hi), None) if is_dense_all else None
        if pf_hit is not None:
            active_slot, g13, g2, s13_g, s2_g = pf_hit
            db = _DBUF
            torch.musa.current_stream().wait_event(db["dma"][active_slot])
            if s13_g is None and getattr(layer, "w13_weight_scale_inv", None) is not None:
                w13_host = layer.w13_weight[lo:hi]
                w2_host = layer.w2_weight[lo:hi]
                s13_host = layer.w13_weight_scale_inv[lo:hi]
                s2_host = layer.w2_weight_scale_inv[lo:hi]
                if ps13_full is not None:
                    cached_s13 = ps13_full[lo:hi]
                    cached_s2 = ps2_full[lo:hi]
        elif not is_dense_all and (hi - lo) > len(group) and p13_full is not None and p2_full is not None:
            cn = len(group)
            e13_shape = tuple(layer.w13_weight.shape[1:])
            e2_shape = tuple(layer.w2_weight.shape[1:])
            cb13 = cn * int(layer.w13_weight[0].numel())
            cb2 = cn * int(layer.w2_weight[0].numel())
            sb13 = cn * int(ps13_full[0].numel()) if ps13_full is not None else 0
            sb2 = cn * int(ps2_full[0].numel()) if ps2_full is not None else 0
            db = _dbuf_state(device, cb13 + cb2, sb13 + sb2)
            active_slot = db["k"] % db["depth"]
            db["k"] += 1
            cst = db["stream"]
            gpu_buf = db["gpus"][active_slot]
            g13 = gpu_buf[:cb13].view(layer.w13_weight.dtype).view((cn,) + e13_shape)
            g2 = gpu_buf[cb13:cb13 + cb2].view(layer.w2_weight.dtype).view((cn,) + e2_shape)
            if ps13_full is not None and ps2_full is not None:
                sbuf = db["sbufs"][active_slot]
                s13_g = sbuf[:sb13].view(ps13_full.dtype).view((cn,) + tuple(ps13_full.shape[1:]))
                s2_g = sbuf[sb13:sb13 + sb2].view(ps2_full.dtype).view((cn,) + tuple(ps2_full.shape[1:]))
            with torch.musa.stream(cst):
                if db["comp_recorded"][active_slot]:
                    cst.wait_event(db["comp"][active_slot])
                for j, e in enumerate(group):
                    g13[j].copy_(p13_full[e], non_blocking=True)
                    g2[j].copy_(p2_full[e], non_blocking=True)
                    if s13_g is not None:
                        s13_g[j].copy_(ps13_full[e], non_blocking=True)
                        s2_g[j].copy_(ps2_full[e], non_blocking=True)
                db["dma"][active_slot].record(cst)
            torch.musa.current_stream().wait_event(db["dma"][active_slot])
            if s13_g is None and getattr(layer, "w13_weight_scale_inv", None) is not None:
                w13_sel = layer.w13_weight[group]
                w2_sel = layer.w2_weight[group]
                s13_sel = layer.w13_weight_scale_inv[group]
                s2_sel = layer.w2_weight_scale_inv[group]
                s13_g = _scale_to_u8(
                    w13_sel.reshape(-1, w13_sel.shape[-1]), s13_sel.reshape(-1, s13_sel.shape[-1])
                ).view(cn, w13_sel.shape[1], -1).to(device)
                s2_g = _scale_to_u8(
                    w2_sel.reshape(-1, w2_sel.shape[-1]), s2_sel.reshape(-1, s2_sel.shape[-1])
                ).view(cn, w2_sel.shape[1], -1).to(device)
            compact_pre = ({e: j for j, e in enumerate(group)}, g13, g2, s13_g, s2_g)
        else:
            w13_host = layer.w13_weight[lo:hi]
            w2_host = layer.w2_weight[lo:hi]
            s13_raw = getattr(layer, "w13_weight_scale_inv", None)
            s2_raw = getattr(layer, "w2_weight_scale_inv", None)
            s13_host = s13_raw[lo:hi] if s13_raw is not None else None
            s2_host = s2_raw[lo:hi] if s2_raw is not None else None
            if ps13_full is not None:
                cached_s13 = ps13_full[lo:hi]
                cached_s2 = ps2_full[lo:hi]
            b13 = w13_host.numel()
            b2 = w2_host.numel()
            if p13_full is not None and p2_full is not None:
                sb13 = int(cached_s13.numel()) if cached_s13 is not None else 0
                sb2 = int(cached_s2.numel()) if cached_s2 is not None else 0
                db = _dbuf_state(device, b13 + b2, sb13 + sb2)
                active_slot = db["k"] % db["depth"]
                db["k"] += 1
                cst = db["stream"]
                gpu_buf = db["gpus"][active_slot]
                g13 = gpu_buf[:b13].view(w13_host.dtype).view(w13_host.shape)
                g2 = gpu_buf[b13:b13 + b2].view(w2_host.dtype).view(w2_host.shape)
                if cached_s13 is not None and cached_s2 is not None:
                    sbuf = db["sbufs"][active_slot]
                    s13_g = sbuf[:sb13].view(cached_s13.dtype).view(cached_s13.shape)
                    s2_g = sbuf[sb13:sb13 + sb2].view(cached_s2.dtype).view(cached_s2.shape)
                with torch.musa.stream(cst):
                    if db["comp_recorded"][active_slot]:
                        cst.wait_event(db["comp"][active_slot])
                    g13.copy_(p13_full[lo:hi], non_blocking=True)
                    g2.copy_(p2_full[lo:hi], non_blocking=True)
                    if s13_g is not None:
                        s13_g.copy_(cached_s13, non_blocking=True)
                        s2_g.copy_(cached_s2, non_blocking=True)
                    db["dma"][active_slot].record(cst)
                torch.musa.current_stream().wait_event(db["dma"][active_slot])
            else:
                stage, gpu = _bulk_buffers(b13 + b2, device)

        if stage is not None:
            st13 = stage[:b13].view(w13_host.dtype).view(w13_host.shape)
            st13.copy_(w13_host)
            st2 = stage[b13:b13 + b2].view(w2_host.dtype).view(w2_host.shape)
            st2.copy_(w2_host)
            g13 = gpu[:b13].view(w13_host.dtype).view(w13_host.shape)
            g13.copy_(st13, non_blocking=True)
            g2 = gpu[b13:b13 + b2].view(w2_host.dtype).view(w2_host.shape)
            g2.copy_(st2, non_blocking=True)

        def _flat_scale(w, sc, cached):
            if cached is not None:
                o = cached.reshape(-1, cached.shape[-1])
                target_shape = tuple(cached.shape)
            else:
                o = _scale_to_u8(w.reshape(-1, w.shape[-1]), sc.reshape(-1, sc.shape[-1]))
                target_shape = (*w.shape[:-1], o.shape[-1])
            return o.to(device, non_blocking=o.is_pinned()).view(*target_shape)

        if s13_g is None and s13_host is not None:
            s13_g = _flat_scale(w13_host, s13_host, cached_s13)
        if s2_g is None and s2_host is not None:
            s2_g = _flat_scale(w2_host, s2_host, cached_s2)

        for b0 in range(0, len(group), bmm_n):
            _bmm_compute_chunk(
                layer, xb, out, flat_w, K, order, offs_l, counts_l,
                group[b0:b0 + bmm_n], lo, g13, g2, s13_g, s2_g,
                H, I, bmm_n, pre=compact_pre, preq=preq,
            )

        if active_slot is not None and _DBUF["comp"] is not None:
            _DBUF["comp"][active_slot].record()
            _DBUF["comp_recorded"][active_slot] = True
        e0 = e1

    if is_dense_all and 0 <= lk < 39:
        _kick_next_chunks(device, lk, chunk)

    return out.to(hidden_states.dtype)


def _get_engine(layer, layer_id: int):
    """Lazily construct the xiaotu_moe CPU AVX-512 engine for a target layer."""
    import numpy as np
    import xiaotu_moe as xm

    if layer_id == 0:
        print(f"[qfnmx engine] imported variant={xm.__variant__}", flush=True)

    w13 = layer.w13_weight.detach().contiguous()
    w2 = layer.w2_weight.detach().contiguous()
    s13 = getattr(layer, "w13_weight_scale_inv", None)
    s2 = getattr(layer, "w2_weight_scale_inv", None)
    assert s13 is not None and s2 is not None, "xiaotu_moe requires fp4 scales"
    E, two_i, _ = w13.shape
    _, H, _ = w2.shape
    inter = two_i // 2
    s13u = _scale_to_u8(w13.reshape(-1, w13.shape[-1]), s13.reshape(-1, s13.shape[-1])).reshape(E, two_i, -1)
    s2u = _scale_to_u8(w2.reshape(-1, w2.shape[-1]), s2.reshape(-1, s2.shape[-1])).reshape(E, H, -1)

    cfg = xm.MOEConfigV2()
    cfg.num_processes = 1
    cfg.process_id = 0
    cfg.gpu_id = 0
    cfg.has_gate_proj = True
    cfg.expert_num = int(E)
    cfg.top_k = int(layer.top_k) if hasattr(layer, "top_k") else 6
    cfg.hidden_size = int(H)
    cfg.intermediate_size = int(inter)
    cfg.max_batch_size = _ENGINE_MAX_BS
    cfg.max_num_seqs = 256
    cfg.stride = 32
    cfg.group_min_len = 10
    cfg.group_max_len = 4096 + 128
    cfg.groupN = 1
    cfg.groupK = 32
    cfg.activation_type = 0
    cfg.swiglu_limit = _swiglu_limit(layer)

    return xm.MOE_MXFP4(
        cfg,
        np.ascontiguousarray(w13.view(torch.uint8).numpy()),
        np.ascontiguousarray(w2.view(torch.uint8).numpy()),
        np.ascontiguousarray(s13u.numpy()),
        np.ascontiguousarray(s2u.numpy()),
        0, 0,
    )


def _conv_bufs(T: int, H: int, K: int) -> dict:
    key = (T, H, K)
    b = _CONV.get(key)
    if b is None:
        b = {
            "ids": torch.empty((T, K), dtype=torch.int32, pin_memory=True),
            "wts": torch.empty((T, K), dtype=torch.float32, pin_memory=True),
            "x": torch.empty((T, H), dtype=torch.uint16, pin_memory=True),
            "out": torch.empty((T, H), dtype=torch.float32, pin_memory=True),
            "out_gpu": torch.empty((T, H), dtype=torch.float32, device="musa"),
        }
        _CONV[key] = b
    return b


def _hot_table_plan() -> dict:
    """Load optional offline .xtup static hot-expert seed table once."""
    global _HOT_TABLE_PLAN
    if _HOT_TABLE_PLAN is not None:
        return _HOT_TABLE_PLAN
    path = str(os.environ.get("XTS_HOT_EXPERTS_TABLE", "") or "").strip()
    if not path:
        _HOT_TABLE_PLAN = {}
        return _HOT_TABLE_PLAN
    budget = int(os.environ.get("XTS_HOT_EXPERTS_BUDGET", "1280") or 0)
    try:
        from sglang.srt.layers.moe.hot_expert_table import (
            allocate_slots,
            per_layer_ranking,
            read_table,
        )

        n_layers, entries = read_table(path)
        ranking = per_layer_ranking(entries)
        total = budget if budget > 0 else sum(len(v) for v in ranking.values())
        slots = allocate_slots(ranking, n_layers, total, 1, priority=entries)
        _HOT_TABLE_PLAN = {
            layer: (slots[layer], list(ranking.get(layer, ()))[: slots[layer]])
            for layer in range(n_layers)
        }
    except Exception as exc:  # noqa: BLE001
        _HOT_TABLE_PLAN = {}
        print(f"[qfnmx hot] WARN: pin table {path!r} unusable: {type(exc).__name__}: {exc}", flush=True)
    return _HOT_TABLE_PLAN


def _get_hot_pool(layer, layer_id: int, device: torch.device, H: int, I: int):
    """Lazily allocate per-layer MXFP4 hot-expert GPU pool (static if table set, else dynamic)."""
    if not _is_target_moe_layer(layer):
        return None
    pool = _HOT_POOLS.get(layer_id)
    if pool is not None:
        return pool
    plan = _hot_table_plan().get(layer_id)
    if plan is not None:
        n_slots, seed = plan[0], plan[1]
        static = True
    else:
        n_slots = int(os.environ.get("XTS_HOT_EXPERTS_PER_LAYER", "32") or 0)
        seed = None
        static = False
    if n_slots <= 0:
        return None
    try:
        from sglang.srt.layers.moe.hot_expert_pool import LayerHotPool

        w13 = layer.w13_weight.detach()
        w2 = layer.w2_weight.detach()
        E = int(w13.shape[0])
        s13 = _pinned_scale_u8(layer, "w13")
        s2 = _pinned_scale_u8(layer, "w2")
        pool = LayerHotPool(
            layer_id=layer_id,
            num_experts=E,
            num_slots=min(n_slots, E),
            seed_experts=seed,
            H=H,
            I=I,
            device=device,
            w13_cpu=w13,
            w2_cpu=w2,
            s13_u8_cpu=s13,
            s2_u8_cpu=s2,
            window=_HOT_WINDOW,
            packed=True,
            static=static,
        )
        _HOT_POOLS[layer_id] = pool
        if layer_id == 0:
            w_bytes = I * H + H * (I // 2)
            mb = min(n_slots, E) * (w_bytes + 2 * I * (H // 32) + H * (I // 32)) / (1 << 20)
            mode = "static" if static else "dynamic"
            print(
                f"[hot-pool] enabled: MXFP4+E8M0 mode={mode} slots={min(n_slots, E)}/layer "
                f"(~{mb:.0f} MiB/layer), window={_HOT_WINDOW}",
                flush=True,
            )
        return pool
    except Exception as exc:  # noqa: BLE001
        print(f"[hot-pool] L{layer_id} init failed: {exc}", flush=True)
        return None


def _engine_decode(
    layer,
    hidden_states: torch.Tensor,
    topk_output,
    out: torch.Tensor = None,
    shared_fn=None,
) -> torch.Tensor:
    device = hidden_states.device
    x = hidden_states.reshape(-1, hidden_states.shape[-1])
    T, H = x.shape
    K = topk_output.topk_ids.shape[-1]
    I = int(layer.w2_weight.shape[-1]) * 2
    layer_id = _layer_key(layer)
    eng = _ENGINES.get(layer_id)
    if eng is None:
        eng = _get_engine(layer, layer_id)
        _ENGINES[layer_id] = eng

    pool = _get_hot_pool(layer, layer_id, device, H, I) if T <= _HOT_MAX_T else None
    max_gpu_cfg = _HOT_MAX_GPU_T1 if T == 1 else _HOT_MAX_GPU_TN
    use_static_v3 = pool is not None and pool.static and T <= _HOT_MAX_T
    lim = _swiglu_limit(layer)
    b = _conv_bufs(T, H, K)

    out_gpu_res = None
    hot_done_ev = None
    run_cpu = True
    n_hit = 0
    shared_out = None

    if use_static_v3:
        from sglang.srt.layers.moe.hot_expert_pool import (
            launch_gpu_hot_experts_direct,
            split_hot_cold_and_d2h,
        )

        x_c = x if x.is_contiguous() else x.contiguous()
        st, _p, _blk, wts_flat = split_hot_cold_and_d2h(
            pool, x_c, topk_output.topk_ids, topk_output.topk_weights,
            T, K, b["ids"], b["wts"], b["x"], max_gpu=max_gpu_cfg,
        )
        d2h_ev = st.get("d2h_ev")
        if d2h_ev is None:
            d2h_ev = torch.musa.Event()
            st["d2h_ev"] = d2h_ev
        d2h_ev.record(torch.musa.current_stream(device))

        shared_out = shared_fn(hidden_states) if shared_fn is not None else None
        out_gpu_res = launch_gpu_hot_experts_direct(pool, st, x_c, wts_flat, T, K, swiglu_limit=lim)
        d2h_ev.synchronize()

        n_miss = int(st["counts_cpu"][0])
        n_hit = int(st["counts_cpu"][1])
        if n_miss == 0:
            run_cpu = False
    else:
        b["ids"].copy_(topk_output.topk_ids, non_blocking=True)
        b["wts"].copy_(topk_output.topk_weights, non_blocking=True)
        b["x"].view(torch.bfloat16).copy_(x, non_blocking=True)
        torch.musa.current_stream().synchronize()

        shared_out = shared_fn(hidden_states) if shared_fn is not None else None

        if pool is not None and T <= _HOT_MAX_T:
            from sglang.srt.layers.moe.hot_expert_pool import launch_gpu_hot_experts

            ids_flat = b["ids"].reshape(-1).tolist()
            wts_flat = b["wts"].reshape(-1).tolist()
            gpu_toks, gpu_slots, gpu_wts, hit_indices = pool.split_and_update(
                ids_flat, wts_flat, T, K, max_gpu_pairs=max_gpu_cfg
            )
            n_hit = len(hit_indices)
            if gpu_toks:
                out_gpu_res, hot_done_ev = launch_gpu_hot_experts(
                    pool, x, gpu_toks, gpu_slots, gpu_wts, T, lim
                )
                if n_hit == T * K:
                    run_cpu = False
                else:
                    w_flat = b["wts"].reshape(-1)
                    i_flat = b["ids"].reshape(-1)
                    for hi in hit_indices:
                        w_flat[hi] = 0.0
                        i_flat[hi] = -1

    if run_cpu:
        eng.cpu_prefill(
            int(T), int(K), int(b["ids"].data_ptr()), int(b["wts"].data_ptr()),
            int(b["x"].data_ptr()), int(b["out"].data_ptr()),
        )
    if hot_done_ev is not None:
        torch.musa.current_stream().wait_event(hot_done_ev)
    if run_cpu:
        b["out_gpu"].copy_(b["out"], non_blocking=True)
        if out_gpu_res is not None and n_hit > 0:
            b["out_gpu"].add_(out_gpu_res)
        if shared_out is not None:
            b["out_gpu"].add_(shared_out.reshape(T, H))
        src = b["out_gpu"]
    elif out_gpu_res is not None:
        if shared_out is not None:
            b["out_gpu"].copy_(out_gpu_res)
            b["out_gpu"].add_(shared_out.reshape(T, H))
            src = b["out_gpu"]
        else:
            src = out_gpu_res
    else:
        src = shared_out.reshape(T, H) if shared_out is not None else hidden_states.new_zeros((T, H))

    if out is not None and out.dtype == hidden_states.dtype:
        if out.shape == src.shape:
            out.copy_(src)
        else:
            out.reshape(T, H).copy_(src)
        return out
    return src.to(hidden_states.dtype).reshape(hidden_states.shape)


class _SimpleTopK:
    __slots__ = ("topk_ids", "topk_weights")

    def __init__(self, topk_ids: torch.Tensor, topk_weights: torch.Tensor):
        self.topk_ids = topk_ids
        self.topk_weights = topk_weights


def _make_graph_break_moe():
    try:
        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
            eager_on_graph,
        )

        @eager_on_graph(
            output_factory=lambda layer, hidden_states, topk_ids, topk_weights: torch.empty_like(hidden_states),
            pass_output=True,
        )
        def _run(layer, hidden_states: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor, out=None):
            res = _cpu_moe_forward_body(layer, hidden_states, _SimpleTopK(topk_ids, topk_weights), out=out)
            if out is not None:
                if res is not out:
                    out.copy_(res)
                return out
            return res

        return _run
    except Exception:
        return None


def _make_graph_break_moe_shared():
    try:
        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
            eager_on_graph,
        )

        @eager_on_graph(
            output_factory=lambda layer, moe_obj, hidden_states, topk_ids, topk_weights: torch.empty_like(hidden_states),
            pass_output=True,
        )
        def _run(layer, moe_obj, hidden_states: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor, out=None):
            res = _cpu_moe_forward_body(
                layer,
                hidden_states,
                _SimpleTopK(topk_ids, topk_weights),
                out=out,
                shared_fn=lambda hs: moe_obj._forward_shared_experts(hs, None),
            )
            if out is not None:
                if res is not out:
                    out.copy_(res)
                return out
            return res

        return _run
    except Exception:
        return None


def _get_draft_gpu_pool(layer, layer_id: int, device: torch.device, H: int, I: int):
    """All-resident MXFP4 GPU pool for DSPARK draft MoE stages (E=128)."""
    pool = _DRAFT_GPU_POOLS.get(layer_id)
    if pool is not None:
        return pool
    if torch.musa.is_current_stream_capturing():
        return None
    try:
        from sglang.srt.layers.moe.hot_expert_pool import LayerHotPool, _get_dev_state

        w13 = layer.w13_weight.detach()
        w2 = layer.w2_weight.detach()
        E = int(w13.shape[0])
        s13 = _pinned_scale_u8(layer, "w13")
        s2 = _pinned_scale_u8(layer, "w2")
        pool = LayerHotPool(
            layer_id=layer_id,
            num_experts=E,
            num_slots=E,
            seed_experts=list(range(E)),
            H=H,
            I=I,
            device=device,
            w13_cpu=w13,
            w2_cpu=w2,
            s13_u8_cpu=s13,
            s2_u8_cpu=s2,
            window=0,
            packed=True,
            static=True,
        )
        _get_dev_state(device, H, I, max_p=192, max_t=_HOT_MAX_T)
        _DRAFT_GPU_POOLS[layer_id] = pool
        w_bytes = I * H + H * (I // 2)
        mb = E * (w_bytes + 2 * I * (H // 32) + H * (I // 32)) / (1 << 20)
        print(f"[dspark-gpu-moe] L{layer_id} all-resident MXFP4 ready: E={E} H={H} I={I} (~{mb:.0f} MiB)", flush=True)
        return pool
    except Exception as exc:  # noqa: BLE001
        print(f"[dspark-gpu-moe] L{layer_id} init failed: {exc}", flush=True)
        return None


def _maybe_draft_gpu_moe(layer, hidden_states: torch.Tensor, topk_output, shared_fn=None):
    """Run DSPARK draft MoE entirely on GPU inside the draft MUSA Graph."""
    if _is_target_moe_layer(layer):
        return None
    H = int(hidden_states.shape[-1])
    T = hidden_states.numel() // H
    if T <= 0 or T > _HOT_MAX_T:
        return None
    I = int(layer.w2_weight.shape[-1]) * 2
    pool = _get_draft_gpu_pool(layer, _layer_key(layer), hidden_states.device, H, I)
    if pool is None:
        return None
    from sglang.srt.layers.moe.hot_expert_pool import forward_gpu_all_resident_fp8

    out = forward_gpu_all_resident_fp8(
        pool, hidden_states, topk_output.topk_ids, topk_output.topk_weights,
        swiglu_limit=_swiglu_limit(layer),
    )
    if shared_fn is not None:
        so = shared_fn(hidden_states)
        if so is not None:
            out = out + so
    return out


def cpu_moe_forward(layer, hidden_states: torch.Tensor, topk_output):
    global _GRAPH_BREAK_MOE, _GRAPH_BREAK_INIT
    draft_out = _maybe_draft_gpu_moe(layer, hidden_states, topk_output)
    if draft_out is not None:
        return draft_out
    if not _GRAPH_BREAK_INIT:
        _GRAPH_BREAK_INIT = True
        _GRAPH_BREAK_MOE = _make_graph_break_moe()
    if _GRAPH_BREAK_MOE is not None:
        return _GRAPH_BREAK_MOE(layer, hidden_states, topk_output.topk_ids, topk_output.topk_weights)
    return _cpu_moe_forward_body(layer, hidden_states, topk_output)


def cpu_moe_forward_with_shared(layer, moe_obj, hidden_states: torch.Tensor, topk_output):
    global _GRAPH_BREAK_MOE_SHARED, _GRAPH_BREAK_SHARED_INIT
    draft_out = _maybe_draft_gpu_moe(
        layer, hidden_states, topk_output,
        shared_fn=lambda hs: moe_obj._forward_shared_experts(hs, None),
    )
    if draft_out is not None:
        return draft_out
    if not _GRAPH_BREAK_SHARED_INIT:
        _GRAPH_BREAK_SHARED_INIT = True
        _GRAPH_BREAK_MOE_SHARED = _make_graph_break_moe_shared()
    if _GRAPH_BREAK_MOE_SHARED is not None:
        return _GRAPH_BREAK_MOE_SHARED(
            layer, moe_obj, hidden_states, topk_output.topk_ids, topk_output.topk_weights
        )
    return _cpu_moe_forward_body(
        layer, hidden_states, topk_output,
        shared_fn=lambda hs: moe_obj._forward_shared_experts(hs, None),
    )


def _cpu_moe_forward_body(
    layer,
    hidden_states: torch.Tensor,
    topk_output,
    out: torch.Tensor = None,
    shared_fn=None,
):
    t_moe = time.perf_counter()
    try:
        return _cpu_moe_forward_inner(layer, hidden_states, topk_output, out=out, shared_fn=shared_fn)
    finally:
        dt = time.perf_counter() - t_moe
        _WALL["moe"] += dt
        _WALL["n"] += 1
        if _WALL["n"] == 1:
            _WALL["t0"] = t_moe
        T = hidden_states.numel() // hidden_states.shape[-1]
        if T >= 512:
            print(f"[wall] T={T} moe={dt * 1000:.1f} ms  cum={_WALL['moe']:.2f}s n={_WALL['n']}", flush=True)


def _cpu_moe_forward_inner(
    layer,
    hidden_states: torch.Tensor,
    topk_output,
    out: torch.Tensor = None,
    shared_fn=None,
):
    device = hidden_states.device
    T_in = hidden_states.numel() // hidden_states.shape[-1]
    if T_in >= _PREFILL_GPU_MIN_TOKENS:
        res = gpu_moe_forward_bulk(layer, hidden_states, topk_output)
        if shared_fn is not None:
            so = shared_fn(hidden_states)
            if so is not None:
                res = res + so
        return res

    layer_id = _layer_key(layer)
    if _engine_enabled() and layer_id not in _ENGINE_FAILED:
        try:
            return _engine_decode(layer, hidden_states, topk_output, out=out, shared_fn=shared_fn)
        except Exception as exc:  # noqa: BLE001
            _ENGINE_FAILED.add(layer_id)
            print(f"[qfnmx engine] layer={layer_id} failed, falling back to torch CPU: {exc}", flush=True)

    # PyTorch CPU fallback used before auto-arm or if a layer fails in xiaotu_moe.
    topk_ids = topk_output.topk_ids
    topk_w = topk_output.topk_weights
    x = hidden_states.reshape(-1, hidden_states.shape[-1])
    T, H = x.shape
    shared_out = shared_fn(hidden_states) if shared_fn is not None else None
    ids = topk_ids.to("cpu", non_blocking=False).to(torch.long)
    wts = topk_w.to("cpu", non_blocking=False).to(torch.float32)
    xc = x.to("cpu", non_blocking=False).to(torch.bfloat16)

    K = ids.shape[1]
    out_cpu = torch.zeros(T, H, dtype=torch.float32)
    flat_ids = ids.reshape(-1)
    flat_w = wts.reshape(-1)
    for e in torch.unique(flat_ids).tolist():
        if e < 0:
            continue
        sel = (flat_ids == e).nonzero().flatten()
        tok = sel // K
        w13, w2 = _get_expert(layer, layer_id, e)
        xi = xc[tok]
        half = w13.shape[0] // 2
        act = torch.nn.functional.silu(torch.nn.functional.linear(xi, w13[:half])) * torch.nn.functional.linear(xi, w13[half:])
        y = torch.nn.functional.linear(act, w2)
        out_cpu.index_add_(0, tok, y.float() * flat_w[sel].unsqueeze(-1))

    res = out_cpu.to(device, non_blocking=False).to(hidden_states.dtype)
    if shared_out is not None:
        res = (res.reshape(T, H) + shared_out.reshape(T, H)).reshape(hidden_states.shape)
    return res


def _install_musa_prefill_opt() -> None:
    try:
        from sglang.srt.layers.moe import musa_prefill_opt

        musa_prefill_opt.install()
    except Exception as exc:  # noqa: BLE001
        print(f"[musa-opt] install failed: {type(exc).__name__}: {exc}", flush=True)


_install_musa_prefill_opt()
