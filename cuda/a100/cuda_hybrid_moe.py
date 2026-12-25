"""CUDA SM80 Hybrid MoE for DeepSeek-V4.1-Flash on A100-PCIE-40GB.

Architecture (A100 SM80 native — zero MUSA hacks, strict 4-bit MXFP4 residency):
- Weights load onto CPU in native checkpoint packed MXFP4 ([w1; w3] int8 nibbles
  + float8_e8m0fnu block-32 scales) without expanding to FP8/BF16 in VRAM.
- Low-batch Decode & CUDA Graph capture (`T < XTS_GPU_PREFILL_MIN_TOKENS` or
  capturing): runs on dual-EPYC 9654 NPS=4 via GCC-16 Zen4 `xiaotu_moe.MOE_MXFP4`
  (`XIAOTU_MOE_NO_AUTO_EP=1`, `.data_ptr()` ABI), optionally overlapped in CUDA
  Graph with a strictly 4-bit MXFP4 GPU hot-expert pool (`XTS_HOT_EXPERTS_BUDGET_GB`)
  using specialized SM80 BF16-width raw-MXFP4 kernels (`sm80_mxfp4_bf16.cu`).
- Prefill (`T >= XTS_GPU_PREFILL_MIN_TOKENS`, eager):
  * Default `XTS_SM80_MXFP4_KERNEL=cuda`: canonical row-major 2-slot Tile-Ring
    (`0.840 GiB/rank` on TP=2, zero staging buffers, zero Triton transpose) with
    SM80 Tensor Core `mma.sync.aligned.m16n8k16` grouped GEMM + BF16x2 SwiGLU.
  * Concurrent Semi-Static CPU+GPU Co-Prefill (`XTS_COPREFILL=1`): 1 dedicated
    physical core per rank (`eng.h2d_core()`, NUMA 0/4) drives GPU Tile-Ring H2D +
    TC compute while all remaining physical cores (`eng.num_workers() == 95`/rank)
    execute AVX512-VNNI W4A8 ALIGN (`_mm512_dpbusd_epi32`) via GIL-releasing
    `eng.cpu_prefill_ptrs(...)`. Task split `f_gpu(T)` is calibrated once at
    warmup per device/machine so GPU and CPU finish in sync.
- Optional GPU residency for MTP/DSPARK (`XTS_HOT_MTP_GPU=1`) keeps MTP weights
  strictly in 4-bit MXFP4 (`~8.96–9.05 MiB/expert/rank`).
"""
from __future__ import annotations

import concurrent.futures
import heapq
import logging
import os
import struct
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_XM_LOADED = False
_XM_MODULE = None
_DEVICE_STATES: Dict[int, "_DeviceRingState"] = {}


def is_enabled() -> bool:
    return os.environ.get("XTS_CPU_EXPERTS", "0") == "1"


def tile_experts_count() -> int:
    return max(1, int(os.environ.get("XTS_TILE_E", "48")))


def gpu_prefill_min_tokens() -> int:
    return max(1, int(os.environ.get("XTS_GPU_PREFILL_MIN_TOKENS", "64")))


def sm80_kernel_mode() -> str:
    mode = os.environ.get("XTS_SM80_MXFP4_KERNEL", "cuda").strip().lower()
    return mode if mode in ("cuda", "triton") else "cuda"


def coprefill_enabled() -> bool:
    return os.environ.get("XTS_COPREFILL", "1") != "0"


def _load_xiaotu_moe():
    """Import torch-first GCC16 Zen4 xiaotu_moe safely."""
    global _XM_LOADED, _XM_MODULE
    if _XM_LOADED:
        return _XM_MODULE
    os.environ.setdefault("XIAOTU_MOE_NO_AUTO_EP", "1")
    xm_path = os.path.expanduser(
        os.environ.get("XTS_XIAOTU_MOE_PATH", "~/lvllm/xiaotu-sglang/xiaotu_moe_zen4")
    )
    if xm_path not in sys.path:
        sys.path.insert(0, xm_path)
    import xiaotu_moe as xm  # noqa: E402

    _XM_MODULE = xm
    _XM_LOADED = True
    logger.info(
        "Loaded xiaotu_moe (%s) from %s with XIAOTU_MOE_NO_AUTO_EP=%s",
        getattr(xm, "_VARIANT", "unknown"),
        xm.__file__,
        os.environ.get("XIAOTU_MOE_NO_AUTO_EP"),
    )
    return xm


def _load_sm80_ops():
    from sglang.srt.layers.moe import sm80_mxfp4_ops as sm80

    sm80.load_sm80_mxfp4_ext()
    return sm80


# ---------------------------------------------------------------------------
# Triton K-major strided byte transpose & split-K MXFP4 grouped GEMM kernels
#   (kept intact for A/B baseline comparisons under XTS_SM80_MXFP4_KERNEL=triton)
# ---------------------------------------------------------------------------


@triton.jit
def _ktranspose_bytes_strided_kernel(
    x_ptr,
    y_ptr,
    A: tl.constexpr,
    B: tl.constexpr,
    sx_e: tl.int64,
    sx_m: tl.int64,
    sy_e: tl.int64,
    sy_m: tl.int64,
    a0: tl.int64,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    """Transpose [Et, A, B] uint8 slice -> y[:, 0:B, a0:a0+A] uint8."""
    e = tl.program_id(0).to(tl.int64)
    pm = tl.program_id(1)
    pn = tl.program_id(2)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    mask = (rm[:, None] < A) & (rn[None, :] < B)
    v = tl.load(
        x_ptr + e * sx_e + rm[:, None].to(tl.int64) * sx_m + rn[None, :],
        mask=mask,
        other=0,
    )
    t_mask = (rn[:, None] < B) & (rm[None, :] < A)
    tl.store(
        y_ptr + e * sy_e + rn[:, None].to(tl.int64) * sy_m + (a0 + rm[None, :]),
        tl.trans(v),
        mask=t_mask,
    )


def _ktranspose_into(
    src: torch.Tensor,
    dst: torch.Tensor,
    a0: int = 0,
) -> None:
    """Strided K-major byte transpose src [Et, A, B] -> dst [Et, B, >=a0+A slice]."""
    Et, A, B = int(src.shape[0]), int(src.shape[1]), int(src.shape[2])
    if Et == 0 or A == 0 or B == 0:
        return
    BM = 32 if A >= 32 else 16
    BN = 64 if B >= 64 else 32
    grid = (Et, triton.cdiv(A, BM), triton.cdiv(B, BN))
    _ktranspose_bytes_strided_kernel[grid](
        src,
        dst,
        A=A,
        B=B,
        sx_e=int(src.stride(0)),
        sx_m=int(src.stride(1)),
        sy_e=int(dst.stride(0)),
        sy_m=int(dst.stride(1)),
        a0=int(a0),
        BM=BM,
        BN=BN,
    )


@triton.jit
def _dequant_e2m1_nib(nib):
    """Bit-exact E2M1 nibble (0..15) -> float32 without exp2."""
    n = nib.to(tl.int32)
    sign = (n >> 3) & 1
    ex = (n >> 1) & 3
    man = n & 1
    sub = tl.where(sign != 0, -0.5, 0.5) * man.to(tl.float32)
    norm_bits = (sign << 31) | ((ex + 126) << 23) | (man << 22)
    return tl.where(ex == 0, sub, norm_bits.to(tl.float32, bitcast=True))


@triton.jit
def _ue8m0_to_f32(u):
    u_i = u.to(tl.int32)
    norm = (u_i << 23).to(tl.float32, bitcast=True)
    denorm = tl.full([], 0x00400000, dtype=tl.int32).to(tl.float32, bitcast=True)
    return tl.where(u_i == 0, denorm, norm)


@triton.jit
def _gate_up_kernel_split(
    x_ptr,
    x_stride,
    tok_ptr,
    seg_ptr,
    w13t_ptr,
    w13t_row_stride,
    s13t_ptr,
    s13t_row_stride,
    inter_ptr,
    inter_ld,
    W13_E,
    S13_E,
    H: tl.constexpr,
    N_TWO_I: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    NS: tl.constexpr,
):
    pid_e = tl.program_id(0)
    pid_n = tl.program_id(1)
    base = tl.load(seg_ptr + pid_e)
    end = tl.load(seg_ptr + pid_e + 1)
    if end <= base:
        return

    n = pid_n * BN + tl.arange(0, BN)
    n_mask = n < N_TWO_I
    w_off = pid_e.to(tl.int64) * W13_E
    s_off = pid_e.to(tl.int64) * S13_E
    mt = 0
    while mt * BM < (end - base):
        g_rows = base + mt * BM + tl.arange(0, BM)
        rmask = g_rows < end
        toks = tl.load(tok_ptr + g_rows, mask=rmask, other=0).to(tl.int64)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for kk in tl.range(0, H, BK, num_stages=NS):
            a = tl.load(
                x_ptr + toks[:, None] * x_stride + (kk + tl.arange(0, BK))[None, :],
                mask=rmask[:, None],
                other=0.0,
            ).to(tl.bfloat16)
            a_e, a_o = tl.split(tl.reshape(a, (BM, BK // 2, 2)))
            b_lo = tl.load(
                w13t_ptr
                + w_off
                + ((kk >> 1) + tl.arange(0, BK // 2))[:, None].to(tl.int64)
                * w13t_row_stride
                + n[None, :],
                mask=n_mask[None, :],
                other=0,
            )
            w_e = _dequant_e2m1_nib(b_lo & 0x0F)
            w_o = _dequant_e2m1_nib((b_lo >> 4) & 0x0F)
            scale_u8 = tl.load(
                s13t_ptr
                + s_off
                + ((kk // 32) + tl.arange(0, BK // 32))[:, None].to(tl.int64)
                * s13t_row_stride
                + n[None, :],
                mask=n_mask[None, :],
                other=127,
            )
            sc = _ue8m0_to_f32(scale_u8)
            sc_h = tl.reshape(
                tl.broadcast_to(sc[:, None, :], (BK // 32, 16, BN)), (BK // 2, BN)
            )
            b_e = (w_e * sc_h).to(tl.bfloat16)
            b_o = (w_o * sc_h).to(tl.bfloat16)
            acc = tl.dot(a_e, b_e, acc)
            acc = tl.dot(a_o, b_o, acc)
        tl.store(
            inter_ptr + g_rows[:, None].to(tl.int64) * inter_ld + n[None, :],
            acc.to(tl.bfloat16),
            mask=rmask[:, None] & n_mask[None, :],
        )
        mt += 1


@triton.jit
def _down_kernel_split(
    inter_ptr,
    inter_ld,
    tok_ptr,
    wts_ptr,
    seg_ptr,
    w2t_ptr,
    w2t_row_stride,
    s2t_ptr,
    s2t_row_stride,
    out_ptr,
    out_ld,
    W2_E,
    S2_E,
    H: tl.constexpr,
    I: tl.constexpr,
    BM: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    NS: tl.constexpr,
    LIMIT: tl.constexpr,
):
    pid_e = tl.program_id(0)
    pid_h = tl.program_id(1)
    base = tl.load(seg_ptr + pid_e)
    end = tl.load(seg_ptr + pid_e + 1)
    if end <= base:
        return

    h = pid_h * BH + tl.arange(0, BH)
    h_mask = h < H
    w_off = pid_e.to(tl.int64) * W2_E
    s_off = pid_e.to(tl.int64) * S2_E
    mt = 0
    while mt * BM < (end - base):
        g_rows = base + mt * BM + tl.arange(0, BM)
        rmask = g_rows < end
        toks = tl.load(tok_ptr + g_rows, mask=rmask, other=0).to(tl.int64)
        wts = tl.load(wts_ptr + g_rows, mask=rmask, other=0.0).to(tl.float32)
        acc = tl.zeros((BM, BH), dtype=tl.float32)
        for kk in tl.range(0, I, BK, num_stages=NS):
            gate = tl.load(
                inter_ptr
                + g_rows[:, None].to(tl.int64) * inter_ld
                + (kk + tl.arange(0, BK))[None, :],
                mask=rmask[:, None],
                other=0.0,
            ).to(tl.float32)
            up = tl.load(
                inter_ptr
                + g_rows[:, None].to(tl.int64) * inter_ld
                + (I + kk + tl.arange(0, BK))[None, :],
                mask=rmask[:, None],
                other=0.0,
            ).to(tl.float32)
            if LIMIT > 0.0:
                gate = tl.minimum(gate, LIMIT)
                up = tl.minimum(tl.maximum(up, -LIMIT), LIMIT)
            act = (gate * (1.0 / (1.0 + tl.math.exp(-gate))) * up).to(tl.bfloat16)
            act_e, act_o = tl.split(tl.reshape(act, (BM, BK // 2, 2)))

            b_lo = tl.load(
                w2t_ptr
                + w_off
                + ((kk >> 1) + tl.arange(0, BK // 2))[:, None].to(tl.int64)
                * w2t_row_stride
                + h[None, :],
                mask=h_mask[None, :],
                other=0,
            )
            w_e = _dequant_e2m1_nib(b_lo & 0x0F)
            w_o = _dequant_e2m1_nib((b_lo >> 4) & 0x0F)
            scale_u8 = tl.load(
                s2t_ptr
                + s_off
                + ((kk // 32) + tl.arange(0, BK // 32))[:, None].to(tl.int64)
                * s2t_row_stride
                + h[None, :],
                mask=h_mask[None, :],
                other=127,
            )
            sc = _ue8m0_to_f32(scale_u8)
            sc_h = tl.reshape(
                tl.broadcast_to(sc[:, None, :], (BK // 32, 16, BH)), (BK // 2, BH)
            )
            b_e = (w_e * sc_h).to(tl.bfloat16)
            b_o = (w_o * sc_h).to(tl.bfloat16)
            acc = tl.dot(act_e, b_e, acc)
            acc = tl.dot(act_o, b_o, acc)

        tl.atomic_add(
            out_ptr + toks[:, None] * out_ld + h[None, :],
            acc * wts[:, None],
            mask=rmask[:, None] & h_mask[None, :],
        )
        mt += 1


# ---------------------------------------------------------------------------
# Device Tile-Ring, Hot-Pool, & Semi-Static Co-Prefill State
# ---------------------------------------------------------------------------


@dataclass
class _HotPoolLayer:
    """Strictly 4-bit row-major MXFP4 resident hot-expert tensors for one layer."""

    expert_to_slot: torch.Tensor  # [E] int32 on GPU (-1 = cold CPU, 0..S-1 = slot)
    is_hot_mask: torch.Tensor  # [E] bool on GPU
    w13_u8: torch.Tensor  # [S, 2*I, H//2] uint8
    s13_u8: torch.Tensor  # [S, 2*I, H//32] uint8
    w2_u8: torch.Tensor  # [S, H, I//2] uint8
    s2_u8: torch.Tensor  # [S, H, I//32] uint8
    hot_eids_cpu: List[int] = field(default_factory=list)
    freq_ema: Optional[torch.Tensor] = None  # [E] float32 on GPU
    samples_seen: int = 0
    steps_since_refresh: int = 0
    refresh_count: int = 0
    hit_assigns: int = 0
    total_assigns: int = 0
    pool_idx: int = -1
    doorkeeper: Optional[List[bool]] = None
    sketch: Optional[List[int]] = None
    lifetime_counts: Optional[List[int]] = None
    aging_ops: int = 0
    hit_fast: float = 0.5
    hit_slow: float = 0.5
    hit_ema_init: bool = False
    swaps_total: int = 0
    burst_count: int = 0
    burst_cooldown: int = 0
    pin_e2s: Optional[torch.Tensor] = None
    pin_mask: Optional[torch.Tensor] = None
    swap_ev: Optional[torch.cuda.Event] = None


@dataclass
class _CoPrefillSchedule:
    t_anchors: List[int]
    f_gpu_anchors: List[float]
    r_gpu_ms_per_e: List[float]
    r_cpu_ms_per_e: List[float]
    t_sync_ms: List[float]


@dataclass
class _DeviceRingState:
    device: torch.device
    hidden_size: int
    inter_size: int
    tile_e: int
    nslots: int
    ns: int
    per13: int
    per2: int
    layout: str  # "rowmajor" or "kmajor"
    max_decode_tokens: int
    side_stream: torch.cuda.Stream
    d2h_stream: torch.cuda.Stream
    cpu_h2d_stream: torch.cuda.Stream
    hot_decode_stream: torch.cuda.Stream
    ring: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]
    dma_w13_nodes: List[torch.Tensor]
    dma_w2_nodes: List[torch.Tensor]
    dma_s13: Optional[torch.Tensor]
    dma_s2: Optional[torch.Tensor]
    decode_out_f32: torch.Tensor
    hot_decode_out_f32: torch.Tensor
    prefill_out_f32: Optional[torch.Tensor] = field(default=None)
    prefill_inter_bf16: Optional[torch.Tensor] = field(default=None)
    prefill_act_bf16: Optional[torch.Tensor] = field(default=None)
    h2d_core: Optional[int] = field(default=None)
    cpu_workers: Optional[int] = field(default=None)
    h2d_executor: Optional[concurrent.futures.ThreadPoolExecutor] = field(default=None)
    cpu_executor: Optional[concurrent.futures.ThreadPoolExecutor] = field(default=None)
    calib: Optional[_CoPrefillSchedule] = field(default=None)
    pin_cap_t: int = field(default=0)
    pin_cap_k: int = field(default=0)
    pin_x_bf16: Optional[torch.Tensor] = field(default=None)
    pin_ids_i32: Optional[torch.Tensor] = field(default=None)
    pin_wts_f32: Optional[torch.Tensor] = field(default=None)
    pin_cpu_out_f32: Optional[torch.Tensor] = field(default=None)
    gpu_cpu_out_f32: Optional[torch.Tensor] = field(default=None)
    hot_layers: List[torch.nn.Module] = field(default_factory=list)
    hot_step_counts: Optional[torch.Tensor] = field(default=None)
    hot_ones_i32: Optional[torch.Tensor] = field(default=None)
    hot_counts_pin: Optional[torch.Tensor] = field(default=None)
    hot_counts_ev: Optional[torch.cuda.Event] = field(default=None)
    hot_counts_pending: bool = field(default=False)
    hot_decode_steps: int = field(default=0)
    hot_poll_rounds: int = field(default=0)
    hot_warmup_done: bool = field(default=False)


def _init_executors(st: _DeviceRingState, eng) -> None:
    if st.h2d_executor is not None and st.cpu_executor is not None:
        return
    dev_idx = st.device.index or 0
    h2d_core = -1
    if hasattr(eng, "h2d_core"):
        try:
            h2d_core = int(eng.h2d_core())
        except Exception:
            h2d_core = -1
    n_workers = None
    if hasattr(eng, "num_workers"):
        try:
            n_workers = int(eng.num_workers())
        except Exception:
            n_workers = None
    st.h2d_core = h2d_core if h2d_core >= 0 else None
    st.cpu_workers = n_workers

    st.h2d_executor = concurrent.futures.ThreadPoolExecutor(
        max_workers=1, thread_name_prefix=f"xts_h2d_dev{dev_idx}"
    )
    st.cpu_executor = concurrent.futures.ThreadPoolExecutor(
        max_workers=1, thread_name_prefix=f"xts_cpu_dev{dev_idx}"
    )

    def _pin_h2d_worker():
        torch.cuda.set_device(dev_idx)
        if st.h2d_core is not None and os.environ.get("XTS_PIN_H2D_THREAD", "1") != "0":
            try:
                os.sched_setaffinity(0, {st.h2d_core})
            except OSError as exc:
                logger.warning("Could not pin H2D thread to core %s: %s", st.h2d_core, exc)

    st.h2d_executor.submit(_pin_h2d_worker).result()


def _ensure_coprefill_host_bufs(st: _DeviceRingState, T: int, K: int) -> None:
    if (
        st.pin_cap_t >= T
        and st.pin_cap_t * st.pin_cap_k >= T * K
        and st.pin_x_bf16 is not None
    ):
        return
    cap_t = max(T, st.pin_cap_t * 2 if st.pin_cap_t else max(512, T))
    cap_k = max(K, st.pin_cap_k)
    H = st.hidden_size
    st.pin_x_bf16 = torch.empty((cap_t, H), dtype=torch.bfloat16, pin_memory=True)
    st.pin_ids_i32 = torch.empty((cap_t, cap_k), dtype=torch.int32, pin_memory=True)
    st.pin_wts_f32 = torch.empty((cap_t, cap_k), dtype=torch.float32, pin_memory=True)
    st.pin_cpu_out_f32 = torch.empty((cap_t, H), dtype=torch.float32, pin_memory=True)
    st.gpu_cpu_out_f32 = torch.empty((cap_t, H), dtype=torch.float32, device=st.device)
    st.pin_cap_t = cap_t
    st.pin_cap_k = cap_k


def _coprefill_pin_views(
    st: _DeviceRingState, T: int, K: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return tightly packed [T, H], [T, K], [T, K] views into pinned Co-Prefill buffers."""
    n_elems = T * K
    return (
        st.pin_x_bf16[:T],
        st.pin_ids_i32.reshape(-1)[:n_elems].view(T, K),
        st.pin_wts_f32.reshape(-1)[:n_elems].view(T, K),
    )


_ACTIVE_FLAGS_MAX_TOKENS = 256
_ACTIVE_TOKEN_FLAGS: Dict[Tuple[str, int], torch.Tensor] = {}
_ACTIVE_TOKEN_ARANGE: Dict[Tuple[str, int], torch.Tensor] = {}


def get_active_token_flags(device: torch.device) -> torch.Tensor:
    """Return persistent bool[256] token-active mask (True=active, False=skip MoE)."""
    dev = torch.device(device)
    key = (dev.type, int(dev.index or 0))
    buf = _ACTIVE_TOKEN_FLAGS.get(key)
    if buf is None:
        buf = torch.ones(_ACTIVE_FLAGS_MAX_TOKENS, dtype=torch.bool, device=dev)
        _ACTIVE_TOKEN_FLAGS[key] = buf
        _ACTIVE_TOKEN_ARANGE[key] = torch.arange(
            _ACTIVE_FLAGS_MAX_TOKENS, dtype=torch.int32, device=dev
        )
    return buf


def mask_active_token_flags(n_valid: torch.Tensor, tier: int) -> Optional[torch.Tensor]:
    """Set flags[:tier] = (arange[:tier] < n_valid) purely on GPU (zero CPU sync)."""
    if tier <= 0 or tier > _ACTIVE_FLAGS_MAX_TOKENS:
        return None
    dev = torch.device(n_valid.device)
    key = (dev.type, int(dev.index or 0))
    flags = get_active_token_flags(dev)
    arange = _ACTIVE_TOKEN_ARANGE[key]
    flags[:tier].copy_(arange[:tier] < n_valid.to(dtype=torch.int32))
    return flags


def reset_active_token_flags(flags: Optional[torch.Tensor], tier: int) -> None:
    """Restore flags[:tier] = True on the current stream after compact verify."""
    if flags is not None and 0 < tier <= int(flags.shape[0]):
        flags[:tier].fill_(True)


def _get_or_create_decode_bufs(
    device: torch.device, max_tokens: int, hidden_size: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    idx = device.index or 0
    st = _DEVICE_STATES.get(idx)
    if st is not None:
        if st.decode_out_f32.shape[0] < max_tokens and not torch.cuda.is_current_stream_capturing():
            st.decode_out_f32 = torch.empty((max_tokens, hidden_size), dtype=torch.float32, device=device)
            st.hot_decode_out_f32 = torch.empty((max_tokens, hidden_size), dtype=torch.float32, device=device)
        return st.decode_out_f32, st.hot_decode_out_f32
    return (
        torch.empty((max_tokens, hidden_size), dtype=torch.float32, device=device),
        torch.empty((max_tokens, hidden_size), dtype=torch.float32, device=device),
    )


def prealloc_tile_ring(
    device: torch.device,
    hidden_size: int,
    inter_size: int,
    shard_geo: dict,
    tile_e: Optional[int] = None,
    nslots: Optional[int] = None,
    max_decode_tokens: Optional[int] = None,
    kernel_mode: Optional[str] = None,
) -> _DeviceRingState:
    """Preallocate shared 2-slot MXFP4 Tile-Ring BEFORE KV pool sizing."""
    if not isinstance(device, torch.device):
        device = torch.device(device)
    dev_idx = device.index or 0
    te = tile_experts_count() if tile_e is None else max(1, int(tile_e))
    slots = max(2, int(os.environ.get("XTS_RING_SLOTS", "2"))) if nslots is None else max(2, int(nslots))
    max_dec = (
        int(os.environ.get("XTS_MAX_DECODE_TOKENS", "512"))
        if max_decode_tokens is None
        else int(max_decode_tokens)
    )
    ns = int(shard_geo["ns"])
    per13 = 2 * int(shard_geo["w13_cbytes"])
    per2 = int(shard_geo["w2_cbytes"])
    H, I = int(hidden_size), int(inter_size)
    kmode = sm80_kernel_mode() if kernel_mode is None else kernel_mode
    layout = "rowmajor" if kmode == "cuda" else "kmajor"
    get_active_token_flags(device)

    existing = _DEVICE_STATES.get(dev_idx)
    if (
        existing is not None
        and existing.tile_e >= te
        and existing.nslots >= slots
        and existing.hidden_size == H
        and existing.inter_size == I
        and existing.ns == ns
        and existing.per13 == per13
        and existing.per2 == per2
        and existing.layout == layout
    ):
        return existing

    # Release old ring tensors cleanly if layout switched (e.g. unit test switching modes)
    if existing is not None:
        existing.ring.clear()
        existing.dma_w13_nodes.clear()
        existing.dma_w2_nodes.clear()
        existing.dma_s13 = None
        existing.dma_s2 = None
        torch.cuda.empty_cache()

    if kmode == "cuda":
        _load_sm80_ops()

    ring = []
    for _ in range(slots):
        if layout == "rowmajor":
            w13_r = torch.empty((te, 2 * I, H // 2), dtype=torch.uint8, device=device)
            s13_r = torch.empty((te, 2 * I, H // 32), dtype=torch.uint8, device=device)
            w2_r = torch.empty((te, H, I // 2), dtype=torch.uint8, device=device)
            s2_r = torch.empty((te, H, I // 32), dtype=torch.uint8, device=device)
            ring.append((w13_r, s13_r, w2_r, s2_r))
        else:
            w13_k = torch.empty((te, H // 2, 2 * I), dtype=torch.uint8, device=device)
            s13_k = torch.empty((te, H // 32, 2 * I), dtype=torch.uint8, device=device)
            w2_k = torch.empty((te, I // 2, H), dtype=torch.uint8, device=device)
            s2_k = torch.empty((te, I // 32, H), dtype=torch.uint8, device=device)
            ring.append((w13_k, s13_k, w2_k, s2_k))

    if layout == "kmajor":
        dma_w13_nodes = [torch.empty((te * per13,), dtype=torch.uint8, device=device) for _ in range(ns)]
        dma_w2_nodes = [torch.empty((te * per2,), dtype=torch.uint8, device=device) for _ in range(ns)]
        dma_s13 = torch.empty((te * 2 * I * (H // 32),), dtype=torch.uint8, device=device)
        dma_s2 = torch.empty((te * H * (I // 32),), dtype=torch.uint8, device=device)
    else:
        dma_w13_nodes = []
        dma_w2_nodes = []
        dma_s13 = None
        dma_s2 = None

    dec_out = torch.empty((max_dec, H), dtype=torch.float32, device=device)
    hot_dec_out = torch.empty((max_dec, H), dtype=torch.float32, device=device)

    ring_bytes = sum(t.numel() * t.element_size() for slot in ring for t in slot)
    stage_bytes = (
        sum(t.numel() for t in dma_w13_nodes)
        + sum(t.numel() for t in dma_w2_nodes)
        + (dma_s13.numel() if dma_s13 is not None else 0)
        + (dma_s2.numel() if dma_s2 is not None else 0)
    )
    logger.info(
        "Preallocated A100 Tile-Ring on %s [%s]: tile_e=%d slots=%d ring=%.1f MiB staging=%.1f MiB (total=%.3f GiB)",
        device,
        layout,
        te,
        slots,
        ring_bytes / (1024**2),
        stage_bytes / (1024**2),
        (ring_bytes + stage_bytes) / (1024**3),
    )

    st = _DeviceRingState(
        device=device,
        hidden_size=H,
        inter_size=I,
        tile_e=te,
        nslots=slots,
        ns=ns,
        per13=per13,
        per2=per2,
        layout=layout,
        max_decode_tokens=max_dec,
        side_stream=torch.cuda.Stream(device=device),
        d2h_stream=torch.cuda.Stream(device=device),
        cpu_h2d_stream=torch.cuda.Stream(device=device),
        hot_decode_stream=torch.cuda.Stream(device=device),
        ring=ring,
        dma_w13_nodes=dma_w13_nodes,
        dma_w2_nodes=dma_w2_nodes,
        dma_s13=dma_s13,
        dma_s2=dma_s2,
        decode_out_f32=dec_out,
        hot_decode_out_f32=hot_dec_out,
    )
    _DEVICE_STATES[dev_idx] = st
    return st


def _dma_single_expert_rowmajor(
    hot_pool: _HotPoolLayer,
    slot: int,
    eng,
    geo: dict,
    eid: int,
    H: int,
    I: int,
    stream_ptr: int,
) -> None:
    """DMA one 4-bit row-major MXFP4 expert from NUMA host shards into hot-pool slot."""
    _dma_contiguous_range_rowmajor(
        (
            hot_pool.w13_u8[slot : slot + 1],
            hot_pool.s13_u8[slot : slot + 1],
            hot_pool.w2_u8[slot : slot + 1],
            hot_pool.s2_u8[slot : slot + 1],
        ),
        eng,
        geo,
        eid,
        eid + 1,
        H,
        I,
        stream_ptr,
    )


DEFAULT_XTUP_SEED_TABLE = "/home/user/lvllm/tmp/pin_1017/expert_pin_freq_merged_20261125.bin"


def _load_xtup_seed_table_with_counts(
    path: Optional[str], expected_E: int
) -> Tuple[Optional[Dict[int, List[int]]], Optional[Dict[int, List[int]]]]:
    """Load XTUP v1/v2 binary per-layer expert frequency rankings (and v2 raw counts)."""
    raw = (path if path is not None else os.environ.get("XTS_HOT_SEED_TABLE", DEFAULT_XTUP_SEED_TABLE)).strip()
    if not raw or raw.lower() in ("0", "off", "false", "none"):
        return None, None
    if not os.path.isfile(raw):
        return None, None
    try:
        with open(raw, "rb") as f:
            hdr = f.read(20)
            if len(hdr) < 20:
                return None, None
            magic, ver, _n_layers, num_e, n_entries = struct.unpack("<4s4I", hdr)
            if (
                magic != b"XTUP"
                or ver not in (1, 2)
                or int(num_e) != int(expected_E)
                or int(n_entries) <= 0
            ):
                logger.warning(
                    "[xts-hot-seed] Ignoring %s (magic=%r ver=%s E=%s expected=%s entries=%s)",
                    raw,
                    magic,
                    ver,
                    num_e,
                    expected_E,
                    n_entries,
                )
                return None, None
            entry_bytes = 4 if ver == 1 else 8
            need_bytes = int(n_entries) * entry_bytes
            body = f.read(need_bytes)
        if len(body) < need_bytes:
            return None, None
        by_layer: Dict[int, List[int]] = {}
        if ver == 1:
            seen_by_layer: Dict[int, set] = {}
            for lid, eid in struct.iter_unpack("<HH", body[:need_bytes]):
                if eid >= expected_E:
                    continue
                s = seen_by_layer.setdefault(lid, set())
                if eid not in s:
                    s.add(eid)
                    by_layer.setdefault(lid, []).append(eid)
            return by_layer, None

        counts_by_layer: Dict[int, List[int]] = {}
        for lid, eid, cnt in struct.iter_unpack("<HHI", body[:need_bytes]):
            if eid >= expected_E or cnt <= 0:
                continue
            arr = counts_by_layer.get(lid)
            if arr is None:
                arr = [0] * expected_E
                counts_by_layer[lid] = arr
            arr[eid] += int(cnt)
        for lid, arr in counts_by_layer.items():
            by_layer[lid] = sorted(
                (e for e in range(expected_E) if arr[e] > 0),
                key=lambda e, a=arr: (-a[e], e),
            )
        return by_layer, counts_by_layer
    except Exception as exc:
        logger.warning("[xts-hot-seed] Failed to parse %s: %s", raw, exc)
        return None, None


def _load_xtup_seed_table(path: Optional[str], expected_E: int) -> Optional[Dict[int, List[int]]]:
    """Load XTUP v1/v2 binary per-layer expert frequency rankings when present and shape-compatible."""
    return _load_xtup_seed_table_with_counts(path, expected_E)[0]


def _plan_per_layer_hot_slots(
    cpu_layers: List[torch.nn.Module],
    total_slots: int,
    counts_by_layer: Optional[Dict[int, List[int]]],
    E0: int,
) -> List[int]:
    """Water-filling greedy per-layer hot-slot allocation maximizing expected global hit rate."""
    L = len(cpu_layers)
    if L <= 0:
        return []
    avg_s = min(E0, max(0, int(total_slots) // L))
    uniform_slots = [avg_s] * L
    if (
        counts_by_layer is None
        or os.environ.get("XTS_HOT_NONUNIFORM", "1") == "0"
        or L <= 1
        or avg_s <= 0
        or avg_s >= E0
    ):
        return uniform_slots

    sorted_probs: List[List[float]] = []
    valid_layers = 0
    for idx, layer in enumerate(cpu_layers):
        lid = int(getattr(layer, "layer_id", idx))
        raw = counts_by_layer.get(lid)
        total_cnt = sum(int(c) for c in raw[:E0] if c > 0) if raw else 0
        if raw and total_cnt > 0:
            inv = 1.0 / float(total_cnt)
            probs = sorted((float(max(0, int(c))) * inv for c in raw[:E0]), reverse=True)
            if len(probs) < E0:
                probs.extend([0.0] * (E0 - len(probs)))
            sorted_probs.append(probs)
            valid_layers += 1
        else:
            sorted_probs.append([1.0 / float(E0)] * E0)

    if valid_layers * 2 < L:
        return uniform_slots

    s_min = max(1, min(avg_s, int(os.environ.get("XTS_HOT_MIN_SLOTS", str(max(1, avg_s // 2))))))
    s_max = min(E0, max(avg_s, int(os.environ.get("XTS_HOT_MAX_SLOTS", str(min(E0, int(round(avg_s * 1.75))))))))
    eff_total = min(int(total_slots), L * s_max)
    if eff_total <= L * s_min:
        return uniform_slots

    slots = [s_min] * L
    rem = eff_total - L * s_min
    heap: List[Tuple[float, int]] = []
    for idx in range(L):
        if slots[idx] < s_max:
            heapq.heappush(heap, (-sorted_probs[idx][slots[idx]], idx))
    while rem > 0 and heap:
        _neg_p, idx = heapq.heappop(heap)
        slots[idx] += 1
        rem -= 1
        if slots[idx] < s_max:
            heapq.heappush(heap, (-sorted_probs[idx][slots[idx]], idx))
    return slots


def _ensure_wtinylfu_state(hot_pool: _HotPoolLayer, E: int) -> None:
    if hot_pool.doorkeeper is None or len(hot_pool.doorkeeper) != E:
        hot_pool.doorkeeper = [False] * E
    if hot_pool.sketch is None or len(hot_pool.sketch) != E:
        hot_pool.sketch = [0] * E
    if hot_pool.lifetime_counts is None or len(hot_pool.lifetime_counts) != E:
        hot_pool.lifetime_counts = [0] * E


def _wtinylfu_update_and_plan_swaps(
    hot_pool: _HotPoolLayer,
    counts_cpu: List[int],
    *,
    allow_refresh: bool = True,
    is_prefill: bool = False,
) -> Tuple[List[Tuple[int, int]], bool]:
    """Update W-TinyLFU (1-bit doorkeeper + 4-bit aging sketch + hit-drop burst) and plan swaps."""
    E = int(hot_pool.is_hot_mask.numel())
    S = int(hot_pool.w13_u8.shape[0])
    _ensure_wtinylfu_state(hot_pool, E)

    step_total = sum(int(c) for c in counts_cpu[:E] if c > 0)
    if step_total <= 0:
        return [], False

    hot_set = set(hot_pool.hot_eids_cpu)
    step_hits = sum(int(counts_cpu[e]) for e in hot_set if 0 <= e < E and counts_cpu[e] > 0)
    hot_pool.hit_assigns += step_hits
    hot_pool.total_assigns += step_total
    hot_pool.samples_seen += step_total

    for e in range(min(E, len(counts_cpu))):
        c = int(counts_cpu[e])
        if c > 0:
            hot_pool.lifetime_counts[e] += c  # type: ignore[index]

    hit_rate = float(step_hits) / float(step_total)
    if not hot_pool.hit_ema_init:
        hot_pool.hit_fast = hit_rate
        hot_pool.hit_slow = hit_rate
        hot_pool.hit_ema_init = True
    elif not is_prefill:
        hot_pool.hit_fast = 0.75 * hot_pool.hit_fast + 0.25 * hit_rate
        hot_pool.hit_slow = 0.96 * hot_pool.hit_slow + 0.04 * hit_rate
    else:
        hot_pool.hit_fast = 0.85 * hot_pool.hit_fast + 0.15 * hit_rate
        hot_pool.hit_slow = 0.98 * hot_pool.hit_slow + 0.02 * hit_rate

    burst_drop = float(os.environ.get("XTS_HOT_BURST_DROP", "0.08"))
    burst_floor = float(os.environ.get("XTS_HOT_BURST_FLOOR", "0.42"))
    raw_burst = (
        (not is_prefill)
        and (hot_pool.samples_seen >= 128)
        and (
            (hot_pool.hit_slow - hot_pool.hit_fast >= burst_drop)
            or (hot_pool.hit_fast < burst_floor)
        )
    )
    is_burst = False
    if hot_pool.burst_cooldown > 0 and not is_prefill:
        hot_pool.burst_cooldown -= 1
    elif raw_burst:
        is_burst = True
        hot_pool.burst_cooldown = max(1, int(os.environ.get("XTS_HOT_BURST_COOLDOWN", "2")))
        hot_pool.burst_count += 1
        # Gently decay dormant experts during genuine workload shift without thrashing steady-state residents.
        for e in range(E):
            c = int(counts_cpu[e]) if e < len(counts_cpu) else 0
            if c <= 0 and hot_pool.sketch[e] > 0:  # type: ignore[index]
                hot_pool.sketch[e] -= 1  # type: ignore[index]

    doorkeeper = hot_pool.doorkeeper  # type: ignore[assignment]
    sketch = hot_pool.sketch  # type: ignore[assignment]
    for e in range(min(E, len(counts_cpu))):
        c = int(counts_cpu[e])
        if c <= 0:
            continue
        if (e in hot_set) or doorkeeper[e] or c >= 2 or is_prefill:
            doorkeeper[e] = True
            sketch[e] = min(15, sketch[e] + c)
        else:
            # Gate 1-hit cold noise with the 1-bit doorkeeper before admitting to sketch.
            doorkeeper[e] = True

    aging_window = max(64, int(os.environ.get("XTS_HOT_AGING_WINDOW", "2048")))
    hot_pool.aging_ops += step_total
    if not is_prefill:
        while hot_pool.aging_ops >= aging_window:
            for e in range(E):
                sketch[e] >>= 1
                doorkeeper[e] = False
            hot_pool.aging_ops -= aging_window

    if (
        not allow_refresh
        or os.environ.get("XTS_HOT_DYNAMIC", "1") == "0"
        or S <= 0
        or S >= E
    ):
        if is_prefill:
            while hot_pool.aging_ops >= aging_window:
                for e in range(E):
                    sketch[e] >>= 1
                    doorkeeper[e] = False
                hot_pool.aging_ops -= aging_window
        return [], is_burst

    normal_cap = max(1, int(os.environ.get("XTS_HOT_MAX_SWAPS_PER_LAYER", "1")))
    burst_cap = max(normal_cap, int(os.environ.get("XTS_HOT_BURST_MAX_SWAPS_PER_LAYER", "2")))
    prewarm_cap = max(normal_cap, int(os.environ.get("XTS_HOT_PREWARM_MAX_SWAPS_PER_LAYER", "2")))
    normal_margin = max(0, int(os.environ.get("XTS_HOT_MIN_MARGIN", "2")))

    if is_prefill:
        max_swaps = prewarm_cap
        margin = 1
        min_cand_cnt = 4
    elif is_burst:
        max_swaps = burst_cap
        margin = 1
        min_cand_cnt = 1
    else:
        max_swaps = normal_cap
        margin = normal_margin
        min_cand_cnt = 1

    def _eff_score(eid: int, is_victim: bool = False) -> int:
        cnt = int(counts_cpu[eid]) if eid < len(counts_cpu) else 0
        if is_prefill:
            boost = min(8, cnt) if (not is_victim and cnt >= 4) else (min(4, cnt) if is_victim and cnt > 0 else 0)
            return sketch[eid] + boost
        if is_burst and not is_victim:
            return sketch[eid] + (min(4, cnt) if cnt >= 2 else 0)
        return sketch[eid]

    candidates = [
        e
        for e in range(E)
        if (e not in hot_set)
        and sketch[e] > 0
        and (int(counts_cpu[e]) if e < len(counts_cpu) else 0) >= min_cand_cnt
    ]
    candidates.sort(
        key=lambda e: (
            -_eff_score(e, is_victim=False),
            -(int(counts_cpu[e]) if e < len(counts_cpu) else 0),
            e,
        )
    )

    victims = list(enumerate(hot_pool.hot_eids_cpu))
    victims.sort(
        key=lambda pair: (
            _eff_score(pair[1], is_victim=True),
            int(counts_cpu[pair[1]]) if pair[1] < len(counts_cpu) else 0,
            -pair[0],
        )
    )

    swaps: List[Tuple[int, int]] = []
    for cand, (slot, victim_eid) in zip(candidates, victims):
        if len(swaps) >= max_swaps:
            break
        if _eff_score(cand, is_victim=False) >= _eff_score(victim_eid, is_victim=True) + margin:
            swaps.append((slot, cand))
        else:
            break

    if is_prefill:
        while hot_pool.aging_ops >= aging_window:
            for e in range(E):
                sketch[e] >>= 1
                doorkeeper[e] = False
            hot_pool.aging_ops -= aging_window

    return swaps, is_burst


def _apply_hot_pool_swaps(
    layer: torch.nn.Module,
    hot_pool: _HotPoolLayer,
    st: _DeviceRingState,
    swaps: List[Tuple[int, int]],
) -> int:
    """Apply planned (slot, new_eid) swaps via non-blocking stream DMA without disturbing CUDA Graphs."""
    if not swaps:
        return 0
    if hot_pool.swap_ev is not None and not hot_pool.swap_ev.query():
        return 0
    eng = getattr(layer, "_xts_cpu_moe_engine", None)
    geo = getattr(layer, "_xts_shard_geo", None)
    if eng is None or geo is None:
        return 0

    E = int(hot_pool.is_hot_mask.numel())
    H, I = st.hidden_size, st.inter_size
    cur = torch.cuda.current_stream(st.device) if st.device.type == "cuda" else None
    cur_stream = cur.cuda_stream if cur is not None else 0

    for slot, new_eid in swaps:
        _dma_single_expert_rowmajor(hot_pool, slot, eng, geo, new_eid, H, I, cur_stream)
        hot_pool.hot_eids_cpu[slot] = new_eid

    if hot_pool.pin_e2s is None or int(hot_pool.pin_e2s.numel()) != E:
        t = torch.full((E,), -1, dtype=torch.int32)
        hot_pool.pin_e2s = t.pin_memory() if st.device.type == "cuda" else t
    if hot_pool.pin_mask is None or int(hot_pool.pin_mask.numel()) != E:
        m = torch.zeros((E,), dtype=torch.bool)
        hot_pool.pin_mask = m.pin_memory() if st.device.type == "cuda" else m

    hot_pool.pin_e2s.fill_(-1)
    hot_pool.pin_mask.fill_(False)
    for slot, eid in enumerate(hot_pool.hot_eids_cpu):
        hot_pool.pin_e2s[eid] = slot
        hot_pool.pin_mask[eid] = True

    hot_pool.expert_to_slot.copy_(hot_pool.pin_e2s, non_blocking=(st.device.type == "cuda"))
    hot_pool.is_hot_mask.copy_(hot_pool.pin_mask, non_blocking=(st.device.type == "cuda"))
    if st.device.type == "cuda" and cur is not None:
        if hot_pool.swap_ev is None:
            hot_pool.swap_ev = torch.cuda.Event()
        hot_pool.swap_ev.record(cur)

    hot_pool.steps_since_refresh = 0
    hot_pool.refresh_count += 1
    hot_pool.swaps_total += len(swaps)
    return len(swaps)


def _dump_xtup_seed_table(path: str, hot_layers: List[torch.nn.Module]) -> None:
    """Atomically write an XTUP v2 binary frequency table (<HHI lid, eid, count) from lifetime counts."""
    if not hot_layers:
        return
    try:
        E = int(hot_layers[0].num_local_experts)
        records = bytearray()
        for idx, layer in enumerate(hot_layers):
            hp: Optional[_HotPoolLayer] = getattr(layer, "_xts_hot_pool", None)
            if hp is None or not hp.lifetime_counts:
                continue
            lid = int(getattr(layer, "layer_id", idx))
            ranked = sorted(range(E), key=lambda e: (-hp.lifetime_counts[e], e))
            for eid in ranked:
                cnt = int(hp.lifetime_counts[eid])
                if cnt > 0:
                    records.extend(struct.pack("<HHI", lid, eid, min(0xFFFFFFFF, cnt)))
        n_entries = len(records) // 8
        if n_entries <= 0:
            return
        hdr = struct.pack("<4s4I", b"XTUP", 2, len(hot_layers), E, n_entries)
        tmp_path = f"{path}.tmp.{os.getpid()}"
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(tmp_path, "wb") as f:
            f.write(hdr)
            f.write(records)
        os.replace(tmp_path, path)
    except Exception as exc:
        logger.warning("[xts-hot-seed] Failed to dump XTUP table to %s: %s", path, exc)


def maybe_poll_decode_hot_pools(device: torch.device | str, tp_rank: int = 0) -> int:
    """Poll non-blocking GPU decode routing histograms and swap hot experts between CUDA Graphs."""
    if os.environ.get("XTS_HOT_DYNAMIC", "1") == "0":
        return 0
    if not isinstance(device, torch.device):
        device = torch.device(device)
    if device.type == "cuda":
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.is_current_stream_capturing():
            return 0
    st = _DEVICE_STATES.get(device.index or 0)
    if st is None or st.hot_step_counts is None or not st.hot_layers:
        return 0

    if not st.hot_warmup_done:
        # Discard dummy CUDA-Graph capture warmup counts before real decode requests arrive.
        st.hot_warmup_done = True
        st.hot_step_counts.zero_()
        st.hot_counts_pending = False
        st.hot_decode_steps = 0
        st.hot_poll_rounds = 0
        return 0

    st.hot_decode_steps += 1
    poll_steps = max(1, int(os.environ.get("XTS_HOT_DECODE_POLL_STEPS", "8")))
    if st.hot_decode_steps % poll_steps != 0:
        return 0

    total_swaps = 0
    E = int(st.hot_counts_pin.shape[1]) if st.hot_counts_pin is not None else int(st.hot_step_counts.shape[1]) - 1
    if (
        st.hot_counts_pending
        and st.hot_counts_pin is not None
        and st.hot_counts_ev is not None
        and (st.device.type != "cuda" or st.hot_counts_ev.query())
    ):
        st.hot_counts_pending = False
        st.hot_poll_rounds += 1
        counts_2d = st.hot_counts_pin.tolist()

        planned: List[Tuple[torch.nn.Module, _HotPoolLayer, List[Tuple[int, int]], bool]] = []
        any_burst = False
        burst_layers = 0
        hit_fast_sum = 0.0
        n_active = 0
        l0_hit = -1.0
        l20_hit = -1.0

        for idx, layer in enumerate(st.hot_layers):
            hp: Optional[_HotPoolLayer] = getattr(layer, "_xts_hot_pool", None)
            if hp is None or idx >= len(counts_2d):
                continue
            swaps, is_burst = _wtinylfu_update_and_plan_swaps(
                hp, counts_2d[idx], allow_refresh=True, is_prefill=False
            )
            n_active += 1
            hit_fast_sum += hp.hit_fast
            lid = int(getattr(layer, "layer_id", idx))
            if lid == 0:
                l0_hit = hp.hit_fast
            elif lid == 20:
                l20_hit = hp.hit_fast
            if is_burst:
                any_burst = True
                burst_layers += 1
            if swaps:
                planned.append((layer, hp, swaps, is_burst))

        if planned:
            normal_global = max(1, int(os.environ.get("XTS_HOT_MAX_SWAPS_PER_POLL", "8")))
            burst_global = max(normal_global, int(os.environ.get("XTS_HOT_BURST_MAX_SWAPS_PER_POLL", "20")))
            global_cap = burst_global if any_burst else normal_global
            # Prioritize bursting and worst-hitting layers first within the per-poll DMA budget.
            planned.sort(key=lambda item: (not item[3], item[1].hit_fast))
            remaining = global_cap
            for layer, hp, swaps, _ in planned:
                if remaining <= 0:
                    break
                take = swaps[:remaining]
                done = _apply_hot_pool_swaps(layer, hp, st, take)
                total_swaps += done
                remaining -= done

        if int(tp_rank) == 0 and n_active > 0 and (
            st.hot_poll_rounds in (1, 3, 5, 10)
            or st.hot_poll_rounds % 10 == 0
        ):
            avg_hit = 100.0 * hit_fast_sum / float(n_active)
            cum_swaps = sum(
                getattr(getattr(ly, "_xts_hot_pool", None), "swaps_total", 0)
                for ly in st.hot_layers
            )
            logger.info(
                "[xts-hot-decode] dev=%s round=%d steps=%d avg_hit=%.1f%% l0=%.1f%% l20=%.1f%% swapped=%d burst_layers=%d cum_swaps=%d",
                st.device,
                st.hot_poll_rounds,
                st.hot_decode_steps,
                avg_hit,
                100.0 * max(0.0, l0_hit),
                100.0 * max(0.0, l20_hit),
                total_swaps,
                burst_layers,
                cum_swaps,
            )

        dump_path = os.environ.get("XTS_HOT_DUMP_SEED_PATH", "").strip()
        if dump_path and int(tp_rank) == 0 and (
            st.hot_poll_rounds in (20, 50) or st.hot_poll_rounds % 50 == 0
        ):
            _dump_xtup_seed_table(dump_path, st.hot_layers)

    if not st.hot_counts_pending and st.hot_counts_pin is not None and st.hot_counts_ev is not None:
        st.hot_counts_pin.copy_(st.hot_step_counts[:, :E], non_blocking=(st.device.type == "cuda"))
        st.hot_step_counts.zero_()
        if st.device.type == "cuda":
            cur = torch.cuda.current_stream(st.device)
            st.hot_counts_ev.record(cur)
        st.hot_counts_pending = True

    return total_swaps


def _maybe_update_and_refresh_hot_pool(
    layer: torch.nn.Module,
    hot_pool: _HotPoolLayer,
    counts_e: torch.Tensor,
    st: _DeviceRingState,
    n_samples: int,
    allow_refresh: bool = True,
    is_prefill: bool = False,
) -> None:
    """Update W-TinyLFU / EMA routing stats and swap hot slots in-place without breaking CUDA Graphs."""
    if torch.cuda.is_current_stream_capturing() or hot_pool.freq_ema is None:
        return
    S = int(hot_pool.w13_u8.shape[0])
    E = int(hot_pool.is_hot_mask.numel())
    if S <= 0 or S >= E:
        return

    counts_cpu = counts_e[:E].detach().cpu().tolist()
    prewarm_ok = allow_refresh and (not is_prefill or os.environ.get("XTS_HOT_PREWARM", "1") != "0")
    prev_samples = int(hot_pool.samples_seen)
    swaps, _ = _wtinylfu_update_and_plan_swaps(
        hot_pool, counts_cpu, allow_refresh=prewarm_ok, is_prefill=is_prefill
    )
    dump_path = os.environ.get("XTS_HOT_DUMP_SEED_PATH", "").strip()
    if (
        is_prefill
        and dump_path
        and hot_pool.pool_idx == 0
        and st.hot_layers
        and ((not torch.distributed.is_initialized()) or torch.distributed.get_rank() == 0)
    ):
        cur_samples = int(hot_pool.samples_seen)
        crossed_init = (not os.path.exists(dump_path)) and cur_samples >= 100_000 and prev_samples < 100_000
        crossed_epoch = (cur_samples // 500_000) > (prev_samples // 500_000)
        if crossed_init or crossed_epoch:
            _dump_xtup_seed_table(dump_path, st.hot_layers)
    if not swaps:
        hot_pool.steps_since_refresh += 1
        return

    done = _apply_hot_pool_swaps(layer, hot_pool, st, swaps)
    if done > 0 and getattr(layer, "layer_id", -1) in (0, 20) and (
        hot_pool.refresh_count <= 2 or hot_pool.refresh_count % 10 == 0
    ):
        hit_pct = 100.0 * hot_pool.hit_assigns / max(1, hot_pool.total_assigns)
        logger.info(
            "[xts-hot] layer=%s dev=%s refresh#%d (%s) swapped=%d/%d samples=%d hit=%.1f%%",
            getattr(layer, "layer_id", "?"),
            st.device,
            hot_pool.refresh_count,
            "prefill-prewarm" if is_prefill else "eager",
            done,
            S,
            hot_pool.samples_seen,
            hit_pct,
        )


def allocate_hot_experts_from_model(
    model: torch.nn.Module, st: _DeviceRingState
) -> None:
    """Allocate a strictly 4-bit row-major MXFP4 resident hot-expert pool across CPU MoE layers."""
    raw_budget = os.environ.get("XTS_HOT_EXPERTS_BUDGET_GB", "0").strip().lower()
    if not raw_budget or raw_budget in ("0", "0.0", "off", "false", "none"):
        return

    cpu_layers = [
        mod
        for mod in model.modules()
        if getattr(mod, "_xts_cpu_moe_engine", None) is not None
        and not getattr(mod, "_xts_is_mtp_gpu", False)
    ]
    if not cpu_layers:
        return

    sm80 = _load_sm80_ops()
    dev = st.device
    H, I = st.hidden_size, st.inter_size
    bytes_per_exp = 2 * I * (H // 2) + 2 * I * (H // 32) + H * (I // 2) + H * (I // 32)
    E0 = int(cpu_layers[0].num_local_experts)

    if raw_budget == "auto":
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
        free_b, total_b = torch.cuda.mem_get_info(dev)
        mem_frac = float(os.environ.get("XTS_MEM_FRAC", "0.75"))
        kv_target = int(os.environ.get("XTS_KV_TARGET_TOKENS", str(4 * 524288)))
        kv_bpt = float(os.environ.get("XTS_KV_BYTES_PER_TOKEN", "1630.0"))
        kv_fixed_gb = float(os.environ.get("XTS_KV_FIXED_RESERVE_GB", "1.15"))
        if os.environ.get("XTS_DSPARK", "0") == "1":
            kv_fixed_gb += 0.65
            if os.environ.get("XTS_HOT_MTP_GPU", "0") == "1":
                kv_fixed_gb += float(os.environ.get("XTS_DRAFT_GPU_RESERVE_GB", "3.45"))
        avail_for_kv_and_hot = free_b - int(total_b * (1.0 - mem_frac))
        if os.environ.get("XTS_TIERED_KV", "0") == "1":
            try:
                from sglang.kernels.ops.attention.tiered_sparse_kv import (
                    compute_dsv4_tiered_kv_reserve_bytes,
                    get_tiered_kv_gpu_hot_tokens,
                    get_tiered_kv_logical_tokens,
                )
            except ImportError:
                from tiered_sparse_kv import (
                    compute_dsv4_tiered_kv_reserve_bytes,
                    get_tiered_kv_gpu_hot_tokens,
                    get_tiered_kv_logical_tokens,
                )
            kv_reserve = compute_dsv4_tiered_kv_reserve_bytes(
                logical_tokens=get_tiered_kv_logical_tokens(4 * 1024 * 1024),
                gpu_hot_tokens=get_tiered_kv_gpu_hot_tokens(131072),
                swa_fixed_bytes=int(0.81 * (1024**3)),
                fixed_reserve_gb=0.0,
                enable_dspark=(os.environ.get("XTS_DSPARK", "0") == "1"),
                hot_mtp_gpu=(os.environ.get("XTS_HOT_MTP_GPU", "0") == "1"),
                draft_gpu_reserve_gb=float(os.environ.get("XTS_DRAFT_GPU_RESERVE_GB", "3.45")),
            )
            # Keep hot-expert pool capped at legacy 46 slots/layer (1849 slots) unless overridden,
            # so freed KV VRAM directly lifts post-18K-prefill safety headroom!
            max_slots_cap = int(os.environ.get("XTS_HOT_EXPERTS_MAX_SLOTS", "1849"))
            budget_bytes = max(0, avail_for_kv_and_hot - kv_reserve)
            total_slots = min(E0 * len(cpu_layers), max_slots_cap, int(budget_bytes // bytes_per_exp))
        else:
            kv_reserve = int(kv_target * kv_bpt * 1.04) + int(kv_fixed_gb * (1024**3))
            budget_bytes = max(0, avail_for_kv_and_hot - kv_reserve)
            total_slots = min(E0 * len(cpu_layers), int(budget_bytes // bytes_per_exp))
        if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
            t_slots = torch.tensor([total_slots], dtype=torch.int64, device=dev)
            torch.distributed.all_reduce(t_slots, op=torch.distributed.ReduceOp.MIN)
            total_slots = int(t_slots.item())
        logger.info(
            "Auto hot-pool sizing on %s: free=%.2fGiB mem_frac=%.2f kv_target=%d "
            "kv_reserve=%.2fGiB hot_budget=%.2fGiB => total_slots=%d (avg=%d/layer)",
            dev,
            free_b / (1024**3),
            mem_frac,
            kv_target,
            kv_reserve / (1024**3),
            budget_bytes / (1024**3),
            total_slots,
            total_slots // len(cpu_layers),
        )
    else:
        budget_gb = float(raw_budget)
        if budget_gb <= 0.0:
            return
        total_slots = min(E0 * len(cpu_layers), int((budget_gb * (1024**3)) // bytes_per_exp))

    if total_slots // len(cpu_layers) <= 0:
        return

    sm80.prealloc_smallm_scratch(dev, I, max_bs=min(32, st.max_decode_tokens))

    xtup_map, xtup_counts = _load_xtup_seed_table_with_counts(None, E0)
    per_layer_slots = _plan_per_layer_hot_slots(cpu_layers, total_slots, xtup_counts, E0)
    if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
        t_per = torch.tensor(per_layer_slots, dtype=torch.int64, device=dev)
        torch.distributed.broadcast(t_per, src=0)
        per_layer_slots = [int(v) for v in t_per.tolist()]

    cur_stream = torch.cuda.current_stream(dev).cuda_stream
    total_bytes = 0
    xtup_seeded_layers = 0
    sample_l0_eids: Optional[List[int]] = None

    for idx, layer in enumerate(cpu_layers):
        E = int(layer.num_local_experts)
        S = min(int(per_layer_slots[idx]), E)
        eng = layer._xts_cpu_moe_engine
        geo = layer._xts_shard_geo

        w13_h = torch.empty((S, 2 * I, H // 2), dtype=torch.uint8, device=dev)
        s13_h = torch.empty((S, 2 * I, H // 32), dtype=torch.uint8, device=dev)
        w2_h = torch.empty((S, H, I // 2), dtype=torch.uint8, device=dev)
        s2_h = torch.empty((S, H, I // 32), dtype=torch.uint8, device=dev)

        lid = int(getattr(layer, "layer_id", idx))
        ranked = xtup_map.get(lid) if xtup_map is not None else None
        used_xtup = bool(ranked)
        if used_xtup:
            seed_eids: List[int] = []
            seen_e = set()
            for eid in ranked:  # type: ignore[union-attr]
                if 0 <= eid < E and eid not in seen_e:
                    seed_eids.append(eid)
                    seen_e.add(eid)
                    if len(seed_eids) == S:
                        break
            if len(seed_eids) < S:
                for eid in range(E):
                    if eid not in seen_e:
                        seed_eids.append(eid)
                        seen_e.add(eid)
                        if len(seed_eids) == S:
                            break
            xtup_seeded_layers += 1
        else:
            seed_eids = list(range(S))

        if seed_eids == list(range(S)):
            _dma_contiguous_range_rowmajor((w13_h, s13_h, w2_h, s2_h), eng, geo, 0, S, H, I, cur_stream)
        else:
            for slot, eid in enumerate(seed_eids):
                _dma_contiguous_range_rowmajor(
                    (
                        w13_h[slot : slot + 1],
                        s13_h[slot : slot + 1],
                        w2_h[slot : slot + 1],
                        s2_h[slot : slot + 1],
                    ),
                    eng,
                    geo,
                    eid,
                    eid + 1,
                    H,
                    I,
                    cur_stream,
                )

        if sample_l0_eids is None:
            sample_l0_eids = seed_eids[:8]

        e2s = torch.full((E,), -1, dtype=torch.int32, device=dev)
        hot_mask = torch.zeros((E,), dtype=torch.bool, device=dev)
        e2s_cpu = torch.full((E,), -1, dtype=torch.int32)
        mask_cpu = torch.zeros((E,), dtype=torch.bool)
        for slot, eid in enumerate(seed_eids):
            e2s_cpu[eid] = slot
            mask_cpu[eid] = True
        e2s.copy_(e2s_cpu.to(device=dev))
        hot_mask.copy_(mask_cpu.to(device=dev))

        init_sketch = [0] * E
        if used_xtup:
            for eid in seed_eids:
                init_sketch[eid] = 4
        pin_e2s = e2s_cpu.pin_memory() if dev.type == "cuda" else e2s_cpu.clone()
        pin_mask = mask_cpu.pin_memory() if dev.type == "cuda" else mask_cpu.clone()

        layer._xts_hot_pool = _HotPoolLayer(
            expert_to_slot=e2s,
            is_hot_mask=hot_mask,
            w13_u8=w13_h,
            s13_u8=s13_h,
            w2_u8=w2_h,
            s2_u8=s2_h,
            hot_eids_cpu=list(seed_eids),
            freq_ema=torch.zeros((E,), dtype=torch.float32, device=dev),
            refresh_count=(1 if used_xtup else 0),
            pool_idx=idx,
            doorkeeper=[False] * E,
            sketch=init_sketch,
            lifetime_counts=[0] * E,
            pin_e2s=pin_e2s,
            pin_mask=pin_mask,
        )
        total_bytes += S * bytes_per_exp

    st.hot_layers = list(cpu_layers)
    st.hot_step_counts = torch.zeros((len(cpu_layers), E0 + 1), dtype=torch.int32, device=dev)
    max_ones = max(4096, int(st.max_decode_tokens) * max(16, int(getattr(cpu_layers[0], "top_k", 8))))
    st.hot_ones_i32 = torch.ones((max_ones,), dtype=torch.int32, device=dev)
    pin_counts = torch.zeros((len(cpu_layers), E0), dtype=torch.int32)
    st.hot_counts_pin = pin_counts.pin_memory() if dev.type == "cuda" else pin_counts
    st.hot_counts_ev = torch.cuda.Event() if dev.type == "cuda" else None
    st.hot_counts_pending = False
    st.hot_decode_steps = 0
    st.hot_poll_rounds = 0
    st.hot_warmup_done = False

    torch.cuda.synchronize(dev)
    allocated_slots = [int(getattr(ly, "_xts_hot_pool").w13_u8.shape[0]) for ly in st.hot_layers]
    min_s = min(allocated_slots)
    max_s = max(allocated_slots)
    avg_s = sum(allocated_slots) / max(1, len(allocated_slots))
    if xtup_map is not None:
        logger.info(
            "[xts-hot-seed] dev=%s loaded XTUP v%s (%d/%d layers seeded, slots=%d..%d avg=%.1f, l0_top8=%s)",
            dev,
            2 if xtup_counts is not None else 1,
            xtup_seeded_layers,
            len(cpu_layers),
            min_s,
            max_s,
            avg_s,
            sample_l0_eids,
        )
    logger.info(
        "Allocated 4-bit MXFP4 hot-expert pool on %s: %.1f experts/layer (%d..%d) x %d layers (%d slots) = %.3f GiB (%.2f MiB/expert)",
        dev,
        avg_s,
        min_s,
        max_s,
        len(cpu_layers),
        sum(allocated_slots),
        total_bytes / (1024**3),
        bytes_per_exp / (1024**2),
    )


def calibrate_coprefill_schedule(
    layer: torch.nn.Module,
    st: _DeviceRingState,
    t_anchors: Optional[Tuple[int, ...]] = None,
) -> Optional[_CoPrefillSchedule]:
    """Measure per-expert GPU vs CPU+sync rates at warmup and compute equilibrium GPU fraction."""
    if not coprefill_enabled() or st.layout != "rowmajor":
        return None
    if st.calib is not None:
        return st.calib

    K = int(layer.top_k)
    if t_anchors is None:
        t_anchors = (128, 512, 2048, 8192) if K <= 8 else (128, 512, 2048)

    override = os.environ.get("XTS_COPREFILL_GPU_RATIO", "").strip()
    if override:
        r = max(0.0, min(1.0, float(override)))
        st.calib = _CoPrefillSchedule(
            t_anchors=list(t_anchors),
            f_gpu_anchors=[r for _ in t_anchors],
            r_gpu_ms_per_e=[0.0 for _ in t_anchors],
            r_cpu_ms_per_e=[0.0 for _ in t_anchors],
            t_sync_ms=[0.0 for _ in t_anchors],
        )
        logger.info("Using explicit XTS_COPREFILL_GPU_RATIO=%.3f on %s", r, st.device)
        return st.calib

    eng = getattr(layer, "_xts_cpu_moe_engine", None)
    if eng is None or not hasattr(eng, "cpu_prefill_ptrs"):
        return None
    _init_executors(st, eng)

    E = int(layer.num_local_experts)
    H = int(layer.hidden_size)
    e_probe = min(64, E)
    if e_probe <= 0:
        return None
    probe_spans = [(e0, min(e0 + st.tile_e, e_probe)) for e0 in range(0, e_probe, st.tile_e)]

    t0_wall = time.perf_counter()
    max_t = max(t_anchors)
    _ensure_coprefill_host_bufs(st, max_t, K)

    # Warm up GPU kernels, Tile-Ring buffers, pinned host buffers, and CPU MOE_MXFP4 scratch up to max_t.
    warm_t = max_t
    xw = torch.randn((warm_t, H), dtype=torch.bfloat16, device=st.device) * 0.25
    idw = torch.arange(warm_t * K, device=st.device, dtype=torch.int32).remainder(E).reshape(warm_t, K)
    wtw = torch.full((warm_t, K), 1.0 / K, dtype=torch.float32, device=st.device)
    _gpu_prefill_tile_ring(layer, xw, idw, wtw, 1.0, expert_spans=probe_spans, zero_out=True)
    idw_cpu = torch.where(idw < e_probe, idw, E)
    px_w, pid_w, pwt_w = _coprefill_pin_views(st, warm_t, K)
    px_w.copy_(xw)
    pid_w.copy_(idw_cpu)
    pwt_w.copy_(wtw)
    torch.cuda.synchronize(st.device)
    eng.cpu_prefill_ptrs(
        warm_t,
        K,
        st.pin_ids_i32.data_ptr(),
        st.pin_wts_f32.data_ptr(),
        st.pin_x_bf16.data_ptr(),
        st.pin_cpu_out_f32.data_ptr(),
    )
    del xw, idw, wtw, idw_cpu
    torch.cuda.synchronize(st.device)

    f_list: List[float] = []
    rg_list: List[float] = []
    rc_list: List[float] = []
    ts_list: List[float] = []

    iters = 2
    for T in t_anchors:
        xt = torch.randn((T, H), dtype=torch.bfloat16, device=st.device) * 0.25
        idt = torch.arange(T * K, device=st.device, dtype=torch.int32).remainder(E).reshape(T, K)
        wtt = torch.full((T, K), 1.0 / K, dtype=torch.float32, device=st.device)
        idt_cpu = torch.where(idt < e_probe, idt, E)

        # Measure GPU rate (PCIe H2D + SM80 TC) for e_probe experts
        torch.cuda.synchronize(st.device)
        tg0 = time.perf_counter()
        for _ in range(iters):
            _gpu_prefill_tile_ring(layer, xt, idt, wtt, 1.0, expert_spans=probe_spans, zero_out=True)
        torch.cuda.synchronize(st.device)
        tg_ms = (time.perf_counter() - tg0) / iters * 1000.0
        r_gpu = tg_ms / float(e_probe)

        # Measure D2H + H2D activation/output sync overhead
        px_t, pid_t, pwt_t = _coprefill_pin_views(st, T, K)
        ts0 = time.perf_counter()
        for _ in range(iters):
            px_t.copy_(xt, non_blocking=True)
            pid_t.copy_(idt_cpu, non_blocking=True)
            pwt_t.copy_(wtt, non_blocking=True)
            st.gpu_cpu_out_f32[:T].copy_(st.pin_cpu_out_f32[:T], non_blocking=True)
        torch.cuda.synchronize(st.device)
        t_sync = (time.perf_counter() - ts0) / iters * 1000.0

        # Untimed CPU warmup for this anchor before timing steady-state VNNI execution
        eng.cpu_prefill_ptrs(
            T,
            K,
            st.pin_ids_i32.data_ptr(),
            st.pin_wts_f32.data_ptr(),
            st.pin_x_bf16.data_ptr(),
            st.pin_cpu_out_f32.data_ptr(),
        )

        # Measure CPU AVX512-VNNI rate for e_probe active experts (at exact T*K/E density)
        tc0 = time.perf_counter()
        for _ in range(iters):
            eng.cpu_prefill_ptrs(
                T,
                K,
                st.pin_ids_i32.data_ptr(),
                st.pin_wts_f32.data_ptr(),
                st.pin_x_bf16.data_ptr(),
                st.pin_cpu_out_f32.data_ptr(),
            )
        tc_ms = (time.perf_counter() - tc0) / iters * 1000.0
        r_cpu = tc_ms / float(e_probe)

        # Equilibrium: E_gpu * r_gpu == (E - E_gpu) * r_cpu + t_sync
        f_gpu = (E * r_cpu + t_sync) / max(1e-6, E * (r_gpu + r_cpu))
        f_gpu = max(0.0, min(1.0, f_gpu))

        f_list.append(round(f_gpu, 4))
        rg_list.append(round(r_gpu, 4))
        rc_list.append(round(r_cpu, 4))
        ts_list.append(round(t_sync, 3))

        del xt, idt, wtt, idt_cpu

    torch.cuda.synchronize(st.device)
    torch.cuda.empty_cache()

    sched = _CoPrefillSchedule(
        t_anchors=list(t_anchors),
        f_gpu_anchors=f_list,
        r_gpu_ms_per_e=rg_list,
        r_cpu_ms_per_e=rc_list,
        t_sync_ms=ts_list,
    )
    st.calib = sched
    elapsed_ms = (time.perf_counter() - t0_wall) * 1000.0
    logger.info(
        "[xts-calib] dev=%s h2d_core=%s cpu_workers=%s (%.0fms): "
        "T=%s r_gpu=%s ms/e r_cpu=%s ms/e t_sync=%s ms => f_gpu=%s",
        st.device,
        st.h2d_core,
        st.cpu_workers,
        elapsed_ms,
        sched.t_anchors,
        sched.r_gpu_ms_per_e,
        sched.r_cpu_ms_per_e,
        sched.t_sync_ms,
        sched.f_gpu_anchors,
    )
    return sched


def _interpolate_f_gpu(sched: _CoPrefillSchedule, T: int) -> float:
    ts = sched.t_anchors
    fs = sched.f_gpu_anchors
    if T <= ts[0]:
        return fs[0]
    if T >= ts[-1]:
        return fs[-1]
    for i in range(len(ts) - 1):
        t0, t1 = ts[i], ts[i + 1]
        if t0 <= T <= t1:
            alpha = float(T - t0) / float(t1 - t0)
            return fs[i] + alpha * (fs[i + 1] - fs[i])
    return fs[-1]


def _interpolate_sched_rates(sched: _CoPrefillSchedule, T: int) -> Tuple[float, float, float]:
    ts = sched.t_anchors
    rgs = sched.r_gpu_ms_per_e
    rcs = sched.r_cpu_ms_per_e
    tss = sched.t_sync_ms
    if T <= ts[0]:
        return float(rgs[0]), float(rcs[0]), float(tss[0])
    if T >= ts[-1]:
        return float(rgs[-1]), float(rcs[-1]), float(tss[-1])
    for i in range(len(ts) - 1):
        t0, t1 = ts[i], ts[i + 1]
        if t0 <= T <= t1:
            a = float(T - t0) / float(t1 - t0)
            return (
                float(rgs[i]) + a * (float(rgs[i + 1]) - float(rgs[i])),
                float(rcs[i]) + a * (float(rcs[i + 1]) - float(rcs[i])),
                float(tss[i]) + a * (float(tss[i + 1]) - float(tss[i])),
            )
    return float(rgs[-1]), float(rcs[-1]), float(tss[-1])


def prealloc_tile_ring_from_model(model: torch.nn.Module) -> Optional[_DeviceRingState]:
    """Inspect loaded FusedMoE layers, preallocate Tile-Ring + optional hot pool + Co-Prefill calib BEFORE KV sizing."""
    if not is_enabled():
        return None
    for mod in model.modules():
        eng = getattr(mod, "_xts_cpu_moe_engine", None)
        if eng is not None and not getattr(mod, "_xts_is_mtp_gpu", False):
            geo = getattr(mod, "_xts_shard_geo", None) or eng.shard_geometry()
            dev = torch.device(f"cuda:{torch.cuda.current_device()}")
            te = min(tile_experts_count(), int(mod.num_local_experts))
            st = prealloc_tile_ring(
                dev,
                mod.hidden_size,
                mod.intermediate_size_per_partition,
                geo,
                tile_e=te,
                max_decode_tokens=getattr(mod, "_xts_max_decode_tokens", None),
            )
            _init_executors(st, eng)
            calibrate_coprefill_schedule(mod, st)
            allocate_hot_experts_from_model(model, st)
            return st
    return None


# ---------------------------------------------------------------------------
# Engine Attachment (called during process_weights_after_loading)
# ---------------------------------------------------------------------------


def _to_u8_e8m0(t: torch.Tensor) -> torch.Tensor:
    t = t.detach().cpu().contiguous()
    if t.dtype in (torch.uint8, getattr(torch, "float8_e8m0fnu", torch.uint8)):
        return t.view(torch.uint8)
    return (t.float().view(torch.uint32) >> 23).to(torch.uint8)


def attach_cpu_moe_engine(layer: torch.nn.Module) -> None:
    """Bind GCC16 Zen4 MOE_MXFP4 engine (or GPU 4-bit MXFP4 for MTP when enabled)."""
    E = int(layer.num_local_experts)
    H = int(layer.hidden_size)
    I = int(layer.intermediate_size_per_partition)
    K = int(layer.top_k)
    rc = getattr(layer, "moe_runner_config", None)
    swiglu_limit = float(getattr(rc, "swiglu_limit", None) or getattr(layer, "swiglu_clamp_limit", None) or 0.0)
    layer_name = getattr(layer, "layer_name", "")

    _lname = layer_name.lower()
    _is_draft_or_mtp = (
        "mtp" in _lname
        or "dspark" in _lname
        or "stages." in _lname
        or (E <= 128 and K <= 4)
    )
    if os.environ.get("XTS_HOT_MTP_GPU", "0") == "1" and _is_draft_or_mtp:
        dev = torch.device(f"cuda:{torch.cuda.current_device()}")
        mtp_backend = os.environ.get("XTS_MTP_BACKEND", "marlin").strip().lower()
        draft_mib = (
            (2 * I * (H // 2) + 2 * I * (H // 32) + H * (I // 2) + H * (I // 32))
            * E
            / (1024**2)
        )
        if mtp_backend == "sm80":
            sm80 = _load_sm80_ops()
            sm80.prealloc_smallm_scratch(dev, I, max_bs=32)
            layer._xts_mtp_rowmajor = _HotPoolLayer(
                expert_to_slot=torch.arange(E, dtype=torch.int32, device=dev),
                is_hot_mask=torch.ones((E,), dtype=torch.bool, device=dev),
                w13_u8=layer.w13_weight.data.detach().to(device=dev).contiguous().view(torch.uint8),
                s13_u8=_to_u8_e8m0(layer.w13_weight_scale_inv.data).to(device=dev).contiguous(),
                w2_u8=layer.w2_weight.data.detach().to(device=dev).contiguous().view(torch.uint8),
                s2_u8=_to_u8_e8m0(layer.w2_weight_scale_inv.data).to(device=dev).contiguous(),
            )
            layer._xts_is_mtp_gpu = True
            layer._xts_mtp_backend = "sm80"
            layer._xts_swiglu_limit = swiglu_limit
            layer._xts_cpu_moe_engine = None
            layer._xts_hot_pool = None
            if os.environ.get("XTS_RELEASE_SOURCE", "1") != "0":
                for pname in ("w13_weight", "w2_weight", "w13_weight_scale_inv", "w2_weight_scale_inv"):
                    p = getattr(layer, pname)
                    p.data = torch.empty(0, dtype=p.data.dtype, device="cpu")
            logger.info(
                "[xts-draft-gpu] layer=%s E=%d H=%d I=%d K=%d backend=%s resident on GPU (%.2f MiB)",
                layer_name,
                E,
                H,
                I,
                K,
                mtp_backend,
                draft_mib,
            )
            return

        from sglang.srt.layers.quantization.marlin_utils_fp4 import (
            prepare_moe_mxfp4_layer_for_marlin,
        )

        for pname in ("w13_weight", "w2_weight", "w13_weight_scale_inv", "w2_weight_scale_inv"):
            p = getattr(layer, pname)
            p.data = p.data.to(device=dev).contiguous()
        layer.orig_dtype = torch.bfloat16
        prepare_moe_mxfp4_layer_for_marlin(layer)
        layer._xts_is_mtp_gpu = True
        layer._xts_mtp_backend = "marlin"
        layer._xts_swiglu_limit = swiglu_limit
        layer._xts_cpu_moe_engine = None
        layer._xts_hot_pool = None
        logger.info(
            "[xts-draft-gpu] layer=%s E=%d H=%d I=%d K=%d backend=%s resident on GPU (%.2f MiB)",
            layer_name,
            E,
            H,
            I,
            K,
            mtp_backend,
            draft_mib,
        )
        return

    xm = _load_xiaotu_moe()
    w13_u8 = layer.w13_weight.data.detach().cpu().contiguous().view(torch.uint8)
    w2_u8 = layer.w2_weight.data.detach().cpu().contiguous().view(torch.uint8)
    s13_u8 = _to_u8_e8m0(layer.w13_weight_scale_inv.data)
    s2_u8 = _to_u8_e8m0(layer.w2_weight_scale_inv.data)

    tp_size = int(getattr(layer, "moe_tp_size", 1))
    tp_rank = int(getattr(layer, "moe_tp_rank", 0))
    max_dec = int(os.environ.get("XTS_MAX_DECODE_TOKENS", "512"))

    cfg = xm.MOEConfigV2()
    cfg.num_processes = tp_size
    cfg.process_id = tp_rank
    cfg.gpu_id = torch.cuda.current_device() if torch.cuda.is_available() else 0
    cfg.has_gate_proj = True
    cfg.expert_num = E
    cfg.top_k = K
    cfg.hidden_size = H
    cfg.intermediate_size = I
    cfg.max_batch_size = max(int(os.environ.get("XTS_CPU_MAX_BATCH", "2048")), max_dec)
    cfg.max_num_seqs = 128
    cfg.stride = 32
    cfg.group_min_len = 10
    cfg.group_max_len = 640
    cfg.groupN = 1
    cfg.groupK = 32
    cfg.activation_type = 0
    cfg.swiglu_limit = swiglu_limit
    cfg.int8_activation = int(os.environ.get("XTS_CPU_INT8_ACTIVATION", "1"))

    eng = xm.MOE_MXFP4(
        cfg,
        w13_u8.data_ptr(),
        w2_u8.data_ptr(),
        s13_u8.data_ptr(),
        s2_u8.data_ptr(),
        0,
        0,
    )
    eng.prepare_decode_buffers(max_dec, K)
    eng.pin_hostbufs()

    layer._xts_cpu_moe_engine = eng
    layer._xts_shard_geo = eng.shard_geometry()
    layer._xts_swiglu_limit = swiglu_limit
    layer._xts_max_decode_tokens = max_dec
    layer._xts_is_mtp_gpu = False
    layer._xts_decode_out_f32 = None
    layer._xts_hot_pool = None

    if torch.cuda.is_available():
        get_active_token_flags(torch.device(f"cuda:{torch.cuda.current_device()}"))

    if os.environ.get("XTS_RELEASE_SOURCE", "1") != "0":
        for pname in ("w13_weight", "w2_weight", "w13_weight_scale_inv", "w2_weight_scale_inv"):
            p = getattr(layer, pname)
            p.data = torch.empty(0, dtype=p.data.dtype, device="cpu")


# ---------------------------------------------------------------------------
# Direct DMA Helpers & Prefill Execution
# ---------------------------------------------------------------------------


def _effective_routed_scaling_factor(layer: torch.nn.Module) -> float:
    rc = getattr(layer, "moe_runner_config", None)
    scale = getattr(rc, "routed_scaling_factor", None)
    if scale is None or float(scale) == 1.0:
        return 1.0
    if getattr(layer, "should_fuse_routed_scaling_factor_in_topk", False):
        return 1.0
    qm_name = type(getattr(layer, "quant_method", None)).__name__
    if qm_name in (
        "Mxfp4FlashinferTrtllmMoEMethod",
        "Mxfp4FlashinferCutlassMoEMethod",
        "Mxfp4MarlinMoEMethod",
        "ExpertPackMoEMethod",
    ):
        return 1.0
    return float(scale)


def _dma_contiguous_range_rowmajor(
    dst_tensors: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    eng,
    geo: dict,
    e0: int,
    e1: int,
    H: int,
    I: int,
    stream_ptr: int,
) -> None:
    """Zero-staging, zero-transpose 2D DMA from NUMA shards straight into row-major [Et, N, K/2] GPU tensors."""
    Et = e1 - e0
    if Et <= 0:
        return
    ns = int(geo["ns"])
    c13, cr13 = int(geo["w13_cbytes"]), int(geo["w13_crows"])
    c2, cr2 = int(geo["w2_cbytes"]), int(geo["w2_crows"])
    per13, per2 = 2 * c13, c2
    rb13, rb2 = H // 2, I // 2
    s13_per = 2 * I * (H // 32)
    s2_per = H * (I // 32)

    w13_base = dst_tensors[0].data_ptr()
    dpitch13 = 2 * I * rb13
    for n in range(ns):
        got = eng.copy_hostbuf_to_device_2d(
            0, n, e0 * per13, w13_base + n * cr13 * rb13,
            dpitch13, per13, c13, Et, stream_ptr,
        )
        if int(got) != Et * c13:
            raise RuntimeError(f"rowmajor w13 gate DMA failed node={n} e=[{e0},{e1}): {got}/{Et*c13}")
        got = eng.copy_hostbuf_to_device_2d(
            0, n, e0 * per13 + c13, w13_base + (I + n * cr13) * rb13,
            dpitch13, per13, c13, Et, stream_ptr,
        )
        if int(got) != Et * c13:
            raise RuntimeError(f"rowmajor w13 up DMA failed node={n} e=[{e0},{e1}): {got}/{Et*c13}")

    w2_base = dst_tensors[2].data_ptr()
    dpitch2 = H * rb2
    for n in range(ns):
        got = eng.copy_hostbuf_to_device_2d(
            1, n, e0 * per2, w2_base + n * cr2 * rb2,
            dpitch2, per2, c2, Et, stream_ptr,
        )
        if int(got) != Et * c2:
            raise RuntimeError(f"rowmajor w2 DMA failed node={n} e=[{e0},{e1}): {got}/{Et*c2}")

    sz_s13 = Et * s13_per
    sz_s2 = Et * s2_per
    got = eng.copy_hostbuf_to_device_2d(
        2, 0, e0 * s13_per, dst_tensors[1].data_ptr(),
        sz_s13, sz_s13, sz_s13, 1, stream_ptr,
    )
    if int(got) != sz_s13:
        raise RuntimeError(f"rowmajor s13 DMA failed e=[{e0},{e1}): {got}/{sz_s13}")
    got = eng.copy_hostbuf_to_device_2d(
        3, 0, e0 * s2_per, dst_tensors[3].data_ptr(),
        sz_s2, sz_s2, sz_s2, 1, stream_ptr,
    )
    if int(got) != sz_s2:
        raise RuntimeError(f"rowmajor s2 DMA failed e=[{e0},{e1}): {got}/{sz_s2}")


def _fill_tile_slot_kmajor(
    slot_tensors: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    st: _DeviceRingState,
    eng,
    geo: dict,
    e0: int,
    e1: int,
    H: int,
    I: int,
) -> None:
    """Legacy Triton path: DMA into staging buffers and run strided byte transpose."""
    Et = e1 - e0
    ns = st.ns
    c13, cr13 = int(geo["w13_cbytes"]), int(geo["w13_crows"])
    c2, cr2 = int(geo["w2_cbytes"]), int(geo["w2_crows"])
    per13, per2 = 2 * c13, c2
    rb13, rb2 = H // 2, I // 2
    s13_per = 2 * I * (H // 32)
    s2_per = H * (I // 32)

    stream_ptr = st.side_stream.cuda_stream
    sz13 = Et * per13
    sz2 = Et * per2
    sz_s13 = Et * s13_per
    sz_s2 = Et * s2_per

    for n in range(ns):
        got = eng.copy_hostbuf_to_device_2d(
            0, n, e0 * per13, st.dma_w13_nodes[n].data_ptr(),
            sz13, sz13, sz13, 1, stream_ptr,
        )
        if int(got) != sz13:
            raise RuntimeError(f"w13 DMA failed node={n} e=[{e0},{e1}): {got}/{sz13}")
    for n in range(ns):
        got = eng.copy_hostbuf_to_device_2d(
            1, n, e0 * per2, st.dma_w2_nodes[n].data_ptr(),
            sz2, sz2, sz2, 1, stream_ptr,
        )
        if int(got) != sz2:
            raise RuntimeError(f"w2 DMA failed node={n} e=[{e0},{e1}): {got}/{sz2}")

    got = eng.copy_hostbuf_to_device_2d(
        2, 0, e0 * s13_per, st.dma_s13.data_ptr(),
        sz_s13, sz_s13, sz_s13, 1, stream_ptr,
    )
    if int(got) != sz_s13:
        raise RuntimeError(f"s13 DMA failed e=[{e0},{e1}): {got}/{sz_s13}")
    got = eng.copy_hostbuf_to_device_2d(
        3, 0, e0 * s2_per, st.dma_s2.data_ptr(),
        sz_s2, sz_s2, sz_s2, 1, stream_ptr,
    )
    if int(got) != sz_s2:
        raise RuntimeError(f"s2 DMA failed e=[{e0},{e1}): {got}/{sz_s2}")

    w13_dst = slot_tensors[0][:Et]
    s13_dst = slot_tensors[1][:Et]
    w2_dst = slot_tensors[2][:Et]
    s2_dst = slot_tensors[3][:Et]

    for n in range(ns):
        blk = st.dma_w13_nodes[n][:sz13].view(Et, 2, cr13, rb13)
        c0 = n * cr13
        _ktranspose_into(blk[:, 0], w13_dst, a0=c0)
        _ktranspose_into(blk[:, 1], w13_dst, a0=I + c0)

    for n in range(ns):
        blk2 = st.dma_w2_nodes[n][:sz2].view(Et, cr2, rb2)
        c0 = n * cr2
        _ktranspose_into(blk2, w2_dst, a0=c0)

    _ktranspose_into(st.dma_s13[:sz_s13].view(Et, 2 * I, H // 32), s13_dst, a0=0)
    _ktranspose_into(st.dma_s2[:sz_s2].view(Et, H, I // 32), s2_dst, a0=0)


def _ensure_prefill_ring_and_sort(
    layer: torch.nn.Module,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    hot_pool: Optional[_HotPoolLayer] = None,
    update_hot: bool = False,
) -> Tuple[
    _DeviceRingState,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    List[int],
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
]:
    T, H = int(hidden_states.shape[0]), int(layer.hidden_size)
    E = int(layer.num_local_experts)
    I = int(layer.intermediate_size_per_partition)
    K = int(topk_ids.shape[1])
    geo = layer._xts_shard_geo
    device = hidden_states.device
    dev_idx = device.index or 0

    st = _DEVICE_STATES.get(dev_idx)
    te_req = min(tile_experts_count(), E)
    want_layout = "rowmajor" if sm80_kernel_mode() == "cuda" else "kmajor"
    if (
        st is None
        or st.tile_e < te_req
        or st.hidden_size != H
        or st.inter_size != I
        or st.layout != want_layout
    ):
        st = prealloc_tile_ring(
            device,
            H,
            I,
            geo,
            tile_e=te_req,
            max_decode_tokens=getattr(layer, "_xts_max_decode_tokens", None),
        )
        _init_executors(st, layer._xts_cpu_moe_engine)

    x_bf16 = hidden_states.contiguous()
    flat_ids = topk_ids.reshape(-1)
    valid_flat = (flat_ids >= 0) & (flat_ids < E)

    if hot_pool is not None and st.layout == "rowmajor":
        if update_hot and st.hot_warmup_done and not torch.cuda.is_current_stream_capturing():
            safe_ids_all = torch.where(valid_flat, flat_ids, E)
            counts_all = torch.bincount(safe_ids_all, minlength=E + 1)[:E]
            _maybe_update_and_refresh_hot_pool(
                layer,
                hot_pool,
                counts_all,
                st,
                int(flat_ids.numel()),
                allow_refresh=(T < 256) or (os.environ.get("XTS_HOT_PREWARM", "1") != "0" and T >= 256),
                is_prefill=(T >= 256),
            )
        safe_zero = torch.where(valid_flat, flat_ids, 0).long()
        is_hot_flat: Optional[torch.Tensor] = valid_flat & hot_pool.is_hot_mask[safe_zero]
        cold_valid_flat = valid_flat & (~is_hot_flat)
    else:
        is_hot_flat = None
        cold_valid_flat = valid_flat

    safe_ids = torch.where(cold_valid_flat, flat_ids, E)
    flat_wts = torch.where(cold_valid_flat, topk_weights.reshape(-1).float(), 0.0)
    order = torch.argsort(safe_ids, stable=True)
    tok_all = (order // K).to(torch.int32).contiguous()
    wts_all = flat_wts[order].contiguous()
    counts = torch.bincount(safe_ids, minlength=E + 1)[:E]
    seg_start = torch.empty((E + 1,), dtype=torch.int32, device=device)
    seg_start[0] = 0
    seg_start[1:] = counts.cumsum(0).to(torch.int32)
    bounds = seg_start.tolist()

    if st.prefill_out_f32 is None or st.prefill_out_f32.shape[0] < T:
        st.prefill_out_f32 = torch.empty((T, H), dtype=torch.float32, device=device)
    return st, x_bf16, tok_all, wts_all, seg_start, bounds, safe_ids, cold_valid_flat, is_hot_flat


def _run_hot_pool_prefill(
    layer: torch.nn.Module,
    st: _DeviceRingState,
    hot_pool: _HotPoolLayer,
    x_bf16: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    is_hot_flat: torch.Tensor,
    out_f32: torch.Tensor,
) -> int:
    """Execute HBM-resident 4-bit MXFP4 hot experts on SM80 TC (zero PCIe H2D), accumulating into out_f32."""
    hot_idx = is_hot_flat.nonzero(as_tuple=False).squeeze(1)
    n_hot = int(hot_idx.numel())
    hot_pool.total_assigns += int(is_hot_flat.numel())
    hot_pool.hit_assigns += n_hot
    if n_hot == 0:
        return 0

    I = st.inter_size
    K = int(topk_ids.shape[1])
    flat_ids = topk_ids.reshape(-1)
    flat_wts = topk_weights.reshape(-1).float()

    hot_tok = (hot_idx // K).to(torch.int32)
    hot_wts = flat_wts[hot_idx]
    hot_slots = hot_pool.expert_to_slot[flat_ids[hot_idx].long()]

    order_h = torch.argsort(hot_slots, stable=True)
    hot_tok_s = hot_tok[order_h].contiguous()
    hot_wts_s = hot_wts[order_h].contiguous()
    hot_slots_s = hot_slots[order_h]

    S = int(hot_pool.w13_u8.shape[0])
    hot_counts = torch.bincount(hot_slots_s.long(), minlength=S)[:S]
    hot_seg = torch.empty((S + 1,), dtype=torch.int32, device=st.device)
    hot_seg[0] = 0
    hot_seg[1:] = hot_counts.cumsum(0).to(torch.int32)

    if st.prefill_inter_bf16 is None or st.prefill_inter_bf16.shape[0] < n_hot:
        st.prefill_inter_bf16 = torch.empty((n_hot, 2 * I), dtype=torch.bfloat16, device=st.device)
    if st.prefill_act_bf16 is None or st.prefill_act_bf16.shape[0] < n_hot:
        st.prefill_act_bf16 = torch.empty((n_hot, I), dtype=torch.bfloat16, device=st.device)

    inter_h = st.prefill_inter_bf16[:n_hot]
    act_h = st.prefill_act_bf16[:n_hot]
    max_e_rows = int(hot_counts.max().item())
    sm80 = _load_sm80_ops()
    limit = float(getattr(layer, "_xts_swiglu_limit", 0.0) or 0.0)

    sm80.mxfp4_grouped_gemm_tc(
        x_bf16, hot_tok_s, None, None, hot_seg, hot_pool.w13_u8, hot_pool.s13_u8, inter_h, max_e_rows
    )
    sm80.clamped_swiglu_bf16(inter_h, act_h, limit)
    sm80.mxfp4_grouped_gemm_tc(
        act_h, None, hot_tok_s, hot_wts_s, hot_seg, hot_pool.w2_u8, hot_pool.s2_u8, out_f32, max_e_rows
    )
    return n_hot


def _run_tile_ring_spans(
    layer: torch.nn.Module,
    st: _DeviceRingState,
    x_bf16: torch.Tensor,
    tok_all: torch.Tensor,
    wts_all: torch.Tensor,
    seg_start: torch.Tensor,
    bounds: List[int],
    tiles: List[Tuple[int, int]],
    compute_stream: torch.cuda.Stream,
    out_f32: torch.Tensor,
) -> None:
    """Execute double-buffered Tile-Ring DMA (side_stream) overlapped with GEMM (compute_stream)."""
    H = st.hidden_size
    I = st.inter_size
    eng = layer._xts_cpu_moe_engine
    geo = layer._xts_shard_geo
    nslots = st.nslots
    limit = float(getattr(layer, "_xts_swiglu_limit", 0.0) or 0.0)

    tiles = [(e0, e1) for e0, e1 in tiles if bounds[e1] > bounds[e0]]
    if not tiles:
        return
    max_tile_rows = max((bounds[e1] - bounds[e0] for e0, e1 in tiles), default=0)
    if max_tile_rows == 0:
        return

    if st.prefill_inter_bf16 is None or st.prefill_inter_bf16.shape[0] < max_tile_rows:
        st.prefill_inter_bf16 = torch.empty((max_tile_rows, 2 * I), dtype=torch.bfloat16, device=st.device)
    if st.layout == "rowmajor" and (
        st.prefill_act_bf16 is None or st.prefill_act_bf16.shape[0] < max_tile_rows
    ):
        st.prefill_act_bf16 = torch.empty((max_tile_rows, I), dtype=torch.bfloat16, device=st.device)

    sm80 = _load_sm80_ops() if st.layout == "rowmajor" else None
    BM = int(os.environ.get("XTS_GPF_BM", "64"))
    BN = int(os.environ.get("XTS_GPF_BN", "64"))
    BK = int(os.environ.get("XTS_GPF_BK", "64"))
    BH = int(os.environ.get("XTS_GPF_BH", "64"))
    NS = int(os.environ.get("XTS_GPF_STAGES", "2"))
    NW = int(os.environ.get("XTS_GPF_WARPS", "4"))

    free: List[Optional[torch.cuda.Event]] = [None] * nslots
    ready: List[Optional[torch.cuda.Event]] = [None] * nslots

    def _issue(idx: int) -> None:
        s = idx % nslots
        e0, e1 = tiles[idx]
        if free[s] is not None:
            st.side_stream.wait_event(free[s])
        with torch.cuda.stream(st.side_stream):
            if st.layout == "rowmajor":
                _dma_contiguous_range_rowmajor(
                    st.ring[s], eng, geo, e0, e1, H, I, st.side_stream.cuda_stream
                )
            else:
                _fill_tile_slot_kmajor(st.ring[s], st, eng, geo, e0, e1, H, I)
            ev = torch.cuda.Event()
            ev.record(st.side_stream)
        ready[s] = ev

    with torch.cuda.stream(compute_stream):
        _issue(0)
        for i, (e0, e1) in enumerate(tiles):
            s = i % nslots
            if ready[s] is not None:
                compute_stream.wait_event(ready[s])
            if i + 1 < len(tiles):
                _issue(i + 1)

            Et = e1 - e0
            row0, row1 = int(bounds[e0]), int(bounds[e1])
            n_rows = row1 - row0
            if n_rows > 0:
                seg_local = (seg_start[e0 : e1 + 1] - row0).contiguous()
                inter_local = st.prefill_inter_bf16[:n_rows]
                tok_local = tok_all[row0:row1]
                wts_local = wts_all[row0:row1]
                t0_slot = st.ring[s][0][:Et]
                t1_slot = st.ring[s][1][:Et]
                t2_slot = st.ring[s][2][:Et]
                t3_slot = st.ring[s][3][:Et]

                if st.layout == "rowmajor":
                    act_local = st.prefill_act_bf16[:n_rows]
                    max_e_rows = max(bounds[e + 1] - bounds[e] for e in range(e0, e1))
                    sm80.mxfp4_grouped_gemm_tc(
                        x_bf16, tok_local, None, None, seg_local, t0_slot, t1_slot, inter_local, max_e_rows
                    )
                    sm80.clamped_swiglu_bf16(inter_local, act_local, limit)
                    sm80.mxfp4_grouped_gemm_tc(
                        act_local, None, tok_local, wts_local, seg_local, t2_slot, t3_slot, out_f32, max_e_rows
                    )
                else:
                    _gate_up_kernel_split[(Et, triton.cdiv(2 * I, BN))](
                        x_bf16,
                        int(x_bf16.stride(0)),
                        tok_local,
                        seg_local,
                        t0_slot,
                        int(t0_slot.stride(1)),
                        t1_slot,
                        int(t1_slot.stride(1)),
                        inter_local,
                        int(inter_local.stride(0)),
                        int(t0_slot.stride(0)),
                        int(t1_slot.stride(0)),
                        H=H,
                        N_TWO_I=2 * I,
                        BM=BM,
                        BN=BN,
                        BK=BK,
                        NS=NS,
                        num_warps=NW,
                    )
                    _down_kernel_split[(Et, triton.cdiv(H, BH))](
                        inter_local,
                        int(inter_local.stride(0)),
                        tok_local,
                        wts_local,
                        seg_local,
                        t2_slot,
                        int(t2_slot.stride(1)),
                        t3_slot,
                        int(t3_slot.stride(1)),
                        out_f32,
                        int(out_f32.stride(0)),
                        int(t2_slot.stride(0)),
                        int(t3_slot.stride(0)),
                        H=H,
                        I=I,
                        BM=BM,
                        BH=BH,
                        BK=BK,
                        NS=NS,
                        LIMIT=limit,
                        num_warps=NW,
                    )

            fe = torch.cuda.Event()
            fe.record(compute_stream)
            free[s] = fe
            ready[s] = None


def _gpu_prefill_tile_ring(
    layer: torch.nn.Module,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    routed_scale: float,
    expert_spans: Optional[List[Tuple[int, int]]] = None,
    zero_out: bool = True,
) -> torch.Tensor:
    T = int(hidden_states.shape[0])
    E = int(layer.num_local_experts)
    hot_pool: Optional[_HotPoolLayer] = (
        getattr(layer, "_xts_hot_pool", None) if expert_spans is None else None
    )
    st, x_bf16, tok_all, wts_all, seg_start, bounds, _, _, is_hot_flat = (
        _ensure_prefill_ring_and_sort(
            layer,
            hidden_states,
            topk_ids,
            topk_weights,
            hot_pool=hot_pool,
            update_hot=(expert_spans is None),
        )
    )
    out_f32 = st.prefill_out_f32[:T]
    if zero_out:
        out_f32.zero_()
    if hot_pool is not None and is_hot_flat is not None and st.layout == "rowmajor":
        _run_hot_pool_prefill(
            layer, st, hot_pool, x_bf16, topk_ids, topk_weights, is_hot_flat, out_f32
        )
    if bounds[E] > 0:
        te = min(st.tile_e, E)
        tiles = (
            expert_spans
            if expert_spans is not None
            else [(e0, min(e0 + te, E)) for e0 in range(0, E, te)]
        )
        cur = torch.cuda.current_stream(st.device)
        _run_tile_ring_spans(layer, st, x_bf16, tok_all, wts_all, seg_start, bounds, tiles, cur, out_f32)
    if routed_scale != 1.0:
        return (out_f32 * routed_scale).to(hidden_states.dtype)
    return out_f32.to(hidden_states.dtype)


def _plan_coprefill_spans(
    E: int,
    tile_e: int,
    sub_te: int,
    target_gpu_e: int,
    bounds: List[int],
) -> Tuple[List[Tuple[int, int]], torch.Tensor]:
    """Select heaviest expert blocks up to target_gpu_e for GPU Tile-Ring and merge adjacent blocks up to tile_e."""
    chunks = [(c0, min(c0 + sub_te, E)) for c0 in range(0, E, sub_te)]
    scored = sorted(
        chunks,
        key=lambda c: (bounds[c[1]] - bounds[c[0]], c[1] - c[0]),
        reverse=True,
    )
    selected = []
    acc_e = 0
    for c0, c1 in scored:
        if acc_e >= target_gpu_e:
            break
        selected.append((c0, c1))
        acc_e += c1 - c0
    selected.sort()

    gpu_spans: List[Tuple[int, int]] = []
    for c0, c1 in selected:
        if gpu_spans and gpu_spans[-1][1] == c0 and (c1 - gpu_spans[-1][0]) <= tile_e:
            gpu_spans[-1] = (gpu_spans[-1][0], c1)
        else:
            gpu_spans.append((c0, c1))

    gpu_mask = torch.zeros((E + 1,), dtype=torch.bool)
    for g0, g1 in gpu_spans:
        gpu_mask[g0:g1] = True
    return gpu_spans, gpu_mask


def _hybrid_coprefill(
    layer: torch.nn.Module,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    routed_scale: float,
) -> torch.Tensor:
    """Run HBM hot pool (if enabled) + calibrated GPU Tile-Ring concurrently with CPU AVX512-VNNI."""
    T = int(hidden_states.shape[0])
    E = int(layer.num_local_experts)
    K = int(topk_ids.shape[1])
    eng = layer._xts_cpu_moe_engine
    hot_pool: Optional[_HotPoolLayer] = getattr(layer, "_xts_hot_pool", None)
    st, x_bf16, tok_all, wts_all, seg_start, bounds, safe_ids, cold_valid_flat, is_hot_flat = (
        _ensure_prefill_ring_and_sort(
            layer,
            hidden_states,
            topk_ids,
            topk_weights,
            hot_pool=hot_pool,
            update_hot=True,
        )
    )
    out_f32 = st.prefill_out_f32[:T]
    out_f32.zero_()
    has_hot_pool = hot_pool is not None and is_hot_flat is not None and st.layout == "rowmajor"

    if bounds[E] == 0:
        if has_hot_pool:
            _run_hot_pool_prefill(
                layer, st, hot_pool, x_bf16, topk_ids, topk_weights, is_hot_flat, out_f32  # type: ignore[arg-type]
            )
        if routed_scale != 1.0:
            return (out_f32 * routed_scale).to(hidden_states.dtype)
        return out_f32.to(hidden_states.dtype)

    _init_executors(st, eng)
    sched = st.calib or calibrate_coprefill_schedule(layer, st)
    n_hot_e = len(hot_pool.hot_eids_cpu) if has_hot_pool else 0  # type: ignore[union-attr]
    cold_e = max(1, E - n_hot_e)

    if sched is None or not hasattr(eng, "cpu_prefill_ptrs") or st.layout != "rowmajor":
        if has_hot_pool:
            _run_hot_pool_prefill(
                layer, st, hot_pool, x_bf16, topk_ids, topk_weights, is_hot_flat, out_f32  # type: ignore[arg-type]
            )
        te = min(st.tile_e, E)
        tiles = [(e0, min(e0 + te, E)) for e0 in range(0, E, te)]
        cur = torch.cuda.current_stream(st.device)
        _run_tile_ring_spans(layer, st, x_bf16, tok_all, wts_all, seg_start, bounds, tiles, cur, out_f32)
        if routed_scale != 1.0:
            return (out_f32 * routed_scale).to(hidden_states.dtype)
        return out_f32.to(hidden_states.dtype)

    f_gpu = _interpolate_f_gpu(sched, T)
    r_gpu, r_cpu, t_sync = _interpolate_sched_rates(sched, T)
    if r_gpu > 0.0 or r_cpu > 0.0:
        x_eq = (cold_e * r_cpu + t_sync) / max(1e-6, r_gpu + (cold_e / float(E)) * r_cpu)
        target_gpu_e = int(round(max(0.0, min(float(cold_e), x_eq))))
    else:
        target_gpu_e = int(round(f_gpu * cold_e))

    if target_gpu_e >= cold_e:
        if has_hot_pool:
            _run_hot_pool_prefill(
                layer, st, hot_pool, x_bf16, topk_ids, topk_weights, is_hot_flat, out_f32  # type: ignore[arg-type]
            )
        te = min(st.tile_e, E)
        tiles = [(e0, min(e0 + te, E)) for e0 in range(0, E, te)]
        cur = torch.cuda.current_stream(st.device)
        _run_tile_ring_spans(layer, st, x_bf16, tok_all, wts_all, seg_start, bounds, tiles, cur, out_f32)
        if routed_scale != 1.0:
            return (out_f32 * routed_scale).to(hidden_states.dtype)
        return out_f32.to(hidden_states.dtype)

    _ensure_coprefill_host_bufs(st, T, K)
    sub_te = max(8, min(st.tile_e, int(os.environ.get("XTS_COPREFILL_CHUNK_E", "16"))))
    gpu_spans, gpu_mask_cpu = _plan_coprefill_spans(E, st.tile_e, sub_te, target_gpu_e, bounds)
    gpu_mask_dev = gpu_mask_cpu.to(device=st.device, non_blocking=False)

    cpu_ids_dev = torch.where(cold_valid_flat & (~gpu_mask_dev[safe_ids]), safe_ids, E).reshape(T, K).to(torch.int32)
    cpu_wts_dev = torch.where(
        cold_valid_flat & (~gpu_mask_dev[safe_ids]), topk_weights.reshape(-1).float(), 0.0
    ).reshape(T, K)

    # Pure CPU AVX512-VNNI branch when neither cold GPU spans nor GPU hot pool exist
    px_v, pid_v, pwt_v = _coprefill_pin_views(st, T, K)
    if not gpu_spans and not has_hot_pool:
        px_v.copy_(x_bf16)
        pid_v.copy_(cpu_ids_dev)
        pwt_v.copy_(cpu_wts_dev)
        torch.cuda.current_stream(st.device).synchronize()
        eng.cpu_prefill_ptrs(
            T,
            K,
            st.pin_ids_i32.data_ptr(),
            st.pin_wts_f32.data_ptr(),
            st.pin_x_bf16.data_ptr(),
            st.pin_cpu_out_f32.data_ptr(),
        )
        st.gpu_cpu_out_f32[:T].copy_(st.pin_cpu_out_f32[:T], non_blocking=False)
        merged_cpu = st.gpu_cpu_out_f32[:T]
        if routed_scale != 1.0:
            return (merged_cpu * routed_scale).to(hidden_states.dtype)
        return merged_cpu.to(hidden_states.dtype)

    cur = torch.cuda.current_stream(st.device)
    ev_in = torch.cuda.Event()
    ev_in.record(cur)

    # out_f32.zero_() is already queued on cur; overlap hot-pool + cold Tile-Ring with CPU cold branch.
    ev_zero = torch.cuda.Event()
    ev_zero.record(cur)

    with torch.cuda.stream(st.d2h_stream):
        st.d2h_stream.wait_event(ev_in)
        px_v.copy_(x_bf16, non_blocking=True)
        pid_v.copy_(cpu_ids_dev, non_blocking=True)
        pwt_v.copy_(cpu_wts_dev, non_blocking=True)
        ev_d2h = torch.cuda.Event()
        ev_d2h.record(st.d2h_stream)

    def _run_cpu_branch() -> None:
        ev_d2h.synchronize()
        eng.cpu_prefill_ptrs(
            T,
            K,
            st.pin_ids_i32.data_ptr(),
            st.pin_wts_f32.data_ptr(),
            st.pin_x_bf16.data_ptr(),
            st.pin_cpu_out_f32.data_ptr(),
        )
        with torch.cuda.device(st.device):
            with torch.cuda.stream(st.cpu_h2d_stream):
                st.gpu_cpu_out_f32[:T].copy_(st.pin_cpu_out_f32[:T], non_blocking=True)
                ev_c2g = torch.cuda.Event()
                ev_c2g.record(st.cpu_h2d_stream)
        return ev_c2g  # type: ignore[return-value]

    def _run_gpu_branch() -> None:
        with torch.cuda.device(st.device), torch.cuda.stream(cur):
            cur.wait_event(ev_zero)
            if has_hot_pool:
                _run_hot_pool_prefill(
                    layer, st, hot_pool, x_bf16, topk_ids, topk_weights, is_hot_flat, out_f32  # type: ignore[arg-type]
                )
            if gpu_spans:
                _run_tile_ring_spans(
                    layer, st, x_bf16, tok_all, wts_all, seg_start, bounds, gpu_spans, cur, out_f32
                )

    fut_cpu = st.cpu_executor.submit(_run_cpu_branch)
    fut_gpu = st.h2d_executor.submit(_run_gpu_branch)

    fut_gpu.result()
    ev_c2g = fut_cpu.result()
    cur.wait_event(ev_c2g)

    merged = out_f32 + st.gpu_cpu_out_f32[:T]
    if routed_scale != 1.0:
        return (merged * routed_scale).to(hidden_states.dtype)
    return merged.to(hidden_states.dtype)


# ---------------------------------------------------------------------------
# Decode Dispatch (CPU Zen4 + Optional Concurrent 4-bit GPU Hot-Expert Pool)
# ---------------------------------------------------------------------------


def _cpu_decode_forward(
    layer: torch.nn.Module,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    routed_scale: float,
) -> torch.Tensor:
    T, H = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    K = int(topk_ids.shape[1])
    eng = layer._xts_cpu_moe_engine
    capturing = torch.cuda.is_current_stream_capturing()

    max_dec = int(getattr(layer, "_xts_max_decode_tokens", 128))
    if not capturing and T > max_dec:
        eng.prepare_decode_buffers(T, K)
        layer._xts_max_decode_tokens = T

    out_f32, hot_out_f32 = _get_or_create_decode_bufs(hidden_states.device, max(T, max_dec), H)
    out_view = out_f32[:T]
    h_bf16 = hidden_states.contiguous()
    E = int(layer.num_local_experts)
    valid_ids = (topk_ids >= 0) & (topk_ids < E)
    flags = get_active_token_flags(hidden_states.device)
    if T <= int(flags.shape[0]):
        valid_ids = valid_ids & flags[:T].unsqueeze(1)
    safe_ids = torch.where(valid_ids, topk_ids, 0).to(torch.int32).contiguous()

    hot_pool: Optional[_HotPoolLayer] = getattr(layer, "_xts_hot_pool", None)
    dev_st = _DEVICE_STATES.get(hidden_states.device.index or 0)
    use_hot = (hot_pool is not None) and (dev_st is not None) and (T <= 32)

    stream_ptr = torch.cuda.current_stream(hidden_states.device).cuda_stream
    layer_id = int(getattr(layer, "layer_id", 0))

    if use_hot:
        sm80 = _load_sm80_ops()
        is_hot = hot_pool.is_hot_mask[safe_ids.long()] & valid_ids
        cold_mask = valid_ids & (~is_hot)
        ids_cold_i32 = safe_ids
        wts_cold_f32 = torch.where(cold_mask, topk_weights, 0.0).to(torch.float32).contiguous()
        wts_all_f32 = torch.where(valid_ids, topk_weights, 0.0).to(torch.float32).contiguous()

        cur = torch.cuda.current_stream(hidden_states.device)
        ev_fork = torch.cuda.Event()
        ev_fork.record(cur)

        hot_stream = dev_st.hot_decode_stream
        hot_view = hot_out_f32[:T]
        with torch.cuda.stream(hot_stream):
            hot_stream.wait_event(ev_fork)
            hot_view.zero_()
            sm80.mxfp4_smallm_moe(
                h_bf16,
                hot_pool.w13_u8,
                hot_pool.s13_u8,
                hot_pool.w2_u8,
                hot_pool.s2_u8,
                torch.where(is_hot, safe_ids, -1).contiguous(),
                wts_all_f32,
                hot_pool.expert_to_slot,
                hot_view,
                float(getattr(layer, "_xts_swiglu_limit", 0.0) or 0.0),
            )
            if (
                dev_st.hot_step_counts is not None
                and dev_st.hot_ones_i32 is not None
                and hot_pool.pool_idx >= 0
            ):
                flat_idx = torch.where(valid_ids.reshape(-1), safe_ids.reshape(-1), E).long()
                n_flat = int(flat_idx.numel())
                if 0 < n_flat <= int(dev_st.hot_ones_i32.numel()):
                    dev_st.hot_step_counts[hot_pool.pool_idx].scatter_add_(
                        0, flat_idx, dev_st.hot_ones_i32[:n_flat]
                    )
            ev_hot = torch.cuda.Event()
            ev_hot.record(hot_stream)

        rc = eng.cpu_decode(
            stream_ptr,
            T,
            K,
            h_bf16.data_ptr(),
            ids_cold_i32.data_ptr(),
            wts_cold_f32.data_ptr(),
            out_view.data_ptr(),
            layer_id,
            0,
        )
        if not capturing and int(rc) != 0:
            raise RuntimeError(f"xiaotu_moe.cpu_decode returned error code rc={rc}")

        cur.wait_event(ev_hot)
        merged = out_view + hot_view
        if routed_scale != 1.0:
            return (merged * routed_scale).to(hidden_states.dtype)
        return merged.to(hidden_states.dtype)

    wts_f32 = torch.where(valid_ids, topk_weights, 0.0).to(torch.float32).contiguous()
    rc = eng.cpu_decode(
        stream_ptr,
        T,
        K,
        h_bf16.data_ptr(),
        safe_ids.data_ptr(),
        wts_f32.data_ptr(),
        out_view.data_ptr(),
        layer_id,
        0,
    )
    if not capturing and int(rc) != 0:
        raise RuntimeError(f"xiaotu_moe.cpu_decode returned error code rc={rc}")

    if (
        hot_pool is not None
        and dev_st is not None
        and dev_st.hot_step_counts is not None
        and dev_st.hot_ones_i32 is not None
        and hot_pool.pool_idx >= 0
    ):
        flat_idx = torch.where(valid_ids.reshape(-1), safe_ids.reshape(-1), E).long()
        n_flat = int(flat_idx.numel())
        if 0 < n_flat <= int(dev_st.hot_ones_i32.numel()):
            dev_st.hot_step_counts[hot_pool.pool_idx].scatter_add_(
                0, flat_idx, dev_st.hot_ones_i32[:n_flat]
            )

    if routed_scale != 1.0:
        return (out_view * routed_scale).to(hidden_states.dtype)
    return out_view.to(hidden_states.dtype)


def forward_hybrid_moe(
    layer: torch.nn.Module,
    hidden_states: torch.Tensor,
    topk_output,
) -> torch.Tensor:
    """FusedMoE forward replacement dispatching decode/prefill/co-prefill/MTP and TP all-reduce."""
    T = int(hidden_states.shape[0])
    if T == 0:
        out = hidden_states.new_empty(hidden_states.shape)
        if getattr(layer, "reduce_results", False) and (
            getattr(layer, "moe_tp_size", 1) > 1 or getattr(layer, "moe_ep_size", 1) > 1
        ):
            from sglang.srt.distributed import tensor_model_parallel_all_reduce

            out = tensor_model_parallel_all_reduce(out)
        return out

    if hasattr(topk_output, "topk_ids"):
        topk_ids = topk_output.topk_ids
        topk_weights = topk_output.topk_weights
        router_logits = getattr(topk_output, "router_logits", None)
    elif isinstance(topk_output, tuple):
        topk_weights, topk_ids = topk_output[:2]
        router_logits = topk_output[2] if len(topk_output) > 2 else None
    else:
        raise TypeError(f"Unsupported topk_output type: {type(topk_output)}")

    routed_scale = _effective_routed_scaling_factor(layer)

    if getattr(layer, "_xts_is_mtp_gpu", False):
        if getattr(layer, "_xts_mtp_backend", "marlin") == "sm80":
            mtp_hp: _HotPoolLayer = layer._xts_mtp_rowmajor
            sm80 = _load_sm80_ops()
            out_f32 = torch.zeros((T, int(layer.hidden_size)), dtype=torch.float32, device=hidden_states.device)
            sm80.mxfp4_smallm_moe(
                hidden_states.to(torch.bfloat16).contiguous(),
                mtp_hp.w13_u8,
                mtp_hp.s13_u8,
                mtp_hp.w2_u8,
                mtp_hp.s2_u8,
                topk_ids.to(torch.int32).contiguous(),
                topk_weights.to(torch.float32).contiguous(),
                mtp_hp.expert_to_slot,
                out_f32,
                float(getattr(layer, "_xts_swiglu_limit", 0.0) or 0.0),
            )
            out = (out_f32 * routed_scale).to(hidden_states.dtype)
        else:
            from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import (
                fused_marlin_moe,
            )

            gating = (
                router_logits
                if router_logits is not None
                else torch.zeros(
                    (T, int(layer.num_experts)),
                    dtype=torch.float32,
                    device=hidden_states.device,
                )
            )
            out = fused_marlin_moe(
                hidden_states=hidden_states.to(torch.bfloat16),
                w1=layer.w13_weight,
                w2=layer.w2_weight,
                w1_scale=layer.w13_weight_scale,
                w2_scale=layer.w2_weight_scale,
                gating_output=gating,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                workspace=layer.workspace,
                num_bits=4,
                is_k_full=True,
                inplace=False,
                routed_scaling_factor=routed_scale,
                clamp_limit=getattr(layer, "_xts_swiglu_limit", None) or None,
            ).to(hidden_states.dtype)
    elif torch.cuda.is_current_stream_capturing() or T < gpu_prefill_min_tokens():
        out = _cpu_decode_forward(layer, hidden_states, topk_ids, topk_weights, routed_scale)
    elif coprefill_enabled() and sm80_kernel_mode() == "cuda":
        out = _hybrid_coprefill(layer, hidden_states, topk_ids, topk_weights, routed_scale)
    else:
        out = _gpu_prefill_tile_ring(layer, hidden_states, topk_ids, topk_weights, routed_scale)

    if getattr(layer, "reduce_results", False) and (
        getattr(layer, "moe_tp_size", 1) > 1 or getattr(layer, "moe_ep_size", 1) > 1
    ):
        from sglang.srt.distributed import tensor_model_parallel_all_reduce

        out = tensor_model_parallel_all_reduce(out)

    return out
