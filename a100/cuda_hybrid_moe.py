"""CUDA SM80 Hybrid MoE for DeepSeek-V4.1-Flash on A100.

Architecture (A100 SM80 native — zero MUSA hacks, strict 4-bit MXFP4 residency):
- Weights load onto CPU in native checkpoint packed MXFP4 ([w1; w3] int8 nibbles
  + float8_e8m0fnu block-32 scales) without expanding to FP8/BF16 in VRAM.
- Low-batch Decode & CUDA Graph capture (`T < XTS_GPU_PREFILL_MIN_TOKENS` or
  capturing): runs on dual-EPYC 9654 NPS=4 (8 NUMA nodes) via GCC-16 Zen4
  `xiaotu_moe.MOE_MXFP4` (`XIAOTU_MOE_NO_AUTO_EP=1`, `.data_ptr()` ABI).
- Prefill (`T >= XTS_GPU_PREFILL_MIN_TOKENS`, eager): runs Tile-Ring H2D DMA
  (`XTS_TILE_E=48`, 2 ping-pong slots, zero full-layer staging buffers) directly
  from the engine's pinned NUMA host shards -> SM80 Triton strided byte
  transpose -> split-K MXFP4 grouped GEMM overlapped on two streams.
- Optional GPU residency for MTP/DSPARK (`XTS_HOT_MTP_GPU=1`) and resident
  4-bit Marlin MXFP4 hot-expert pool (`XTS_HOT_EXPERTS_BUDGET_GB`) keep
  weights strictly in 4-bit MXFP4 (`~8.96 MiB/expert/rank`).
"""
from __future__ import annotations

import logging
import os
import sys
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


# ---------------------------------------------------------------------------
# Triton K-major strided byte transpose & split-K MXFP4 grouped GEMM kernels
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
# Device Tile-Ring & scratch state (zero full-layer VRAM buffers)
# ---------------------------------------------------------------------------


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
    side_stream: torch.cuda.Stream
    ring: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]
    dma_w13_nodes: List[torch.Tensor]
    dma_w2_nodes: List[torch.Tensor]
    dma_s13: torch.Tensor
    dma_s2: torch.Tensor
    decode_out_f32: torch.Tensor
    prefill_out_f32: Optional[torch.Tensor] = field(default=None)
    prefill_inter_bf16: Optional[torch.Tensor] = field(default=None)


def _get_or_create_decode_buf(
    device: torch.device, max_tokens: int, hidden_size: int
) -> torch.Tensor:
    idx = device.index or 0
    st = _DEVICE_STATES.get(idx)
    if st is not None:
        if st.decode_out_f32.shape[0] < max_tokens and not torch.cuda.is_current_stream_capturing():
            st.decode_out_f32 = torch.empty(
                (max_tokens, hidden_size), dtype=torch.float32, device=device
            )
        return st.decode_out_f32
    # Lazy pre-decode scratch before full ring prealloc (e.g. unit test)
    return torch.empty((max_tokens, hidden_size), dtype=torch.float32, device=device)


def prealloc_tile_ring(
    device: torch.device,
    hidden_size: int,
    inter_size: int,
    shard_geo: dict,
    tile_e: Optional[int] = None,
    nslots: Optional[int] = None,
    max_decode_tokens: Optional[int] = None,
) -> _DeviceRingState:
    """Preallocate shared 2-slot K-major MXFP4 Tile-Ring + DMA staging BEFORE KV sizing."""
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
    ):
        return existing

    ring = []
    for _ in range(slots):
        w13_k = torch.empty((te, H // 2, 2 * I), dtype=torch.uint8, device=device)
        s13_k = torch.empty((te, H // 32, 2 * I), dtype=torch.uint8, device=device)
        w2_k = torch.empty((te, I // 2, H), dtype=torch.uint8, device=device)
        s2_k = torch.empty((te, I // 32, H), dtype=torch.uint8, device=device)
        ring.append((w13_k, s13_k, w2_k, s2_k))

    dma_w13_nodes = [
        torch.empty((te * per13,), dtype=torch.uint8, device=device) for _ in range(ns)
    ]
    dma_w2_nodes = [
        torch.empty((te * per2,), dtype=torch.uint8, device=device) for _ in range(ns)
    ]
    dma_s13 = torch.empty((te * 2 * I * (H // 32),), dtype=torch.uint8, device=device)
    dma_s2 = torch.empty((te * H * (I // 32),), dtype=torch.uint8, device=device)
    dec_out = torch.empty((max_dec, H), dtype=torch.float32, device=device)

    ring_bytes = sum(t.numel() * t.element_size() for slot in ring for t in slot)
    stage_bytes = (
        sum(t.numel() for t in dma_w13_nodes)
        + sum(t.numel() for t in dma_w2_nodes)
        + dma_s13.numel()
        + dma_s2.numel()
    )
    logger.info(
        "Preallocated A100 Tile-Ring on %s: tile_e=%d slots=%d ring=%.1f MiB staging=%.1f MiB (total=%.2f GiB)",
        device,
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
        side_stream=torch.cuda.Stream(device=device),
        ring=ring,
        dma_w13_nodes=dma_w13_nodes,
        dma_w2_nodes=dma_w2_nodes,
        dma_s13=dma_s13,
        dma_s2=dma_s2,
        decode_out_f32=dec_out,
    )
    _DEVICE_STATES[dev_idx] = st
    return st


def prealloc_tile_ring_from_model(model: torch.nn.Module) -> Optional[_DeviceRingState]:
    """Inspect loaded FusedMoE layers and preallocate shared Tile-Ring BEFORE KV pool sizing."""
    if not is_enabled():
        return None
    for mod in model.modules():
        eng = getattr(mod, "_xts_cpu_moe_engine", None)
        if eng is not None:
            geo = getattr(mod, "_xts_shard_geo", None) or eng.shard_geometry()
            dev = torch.device(f"cuda:{torch.cuda.current_device()}")
            te = min(tile_experts_count(), int(mod.num_local_experts))
            return prealloc_tile_ring(
                dev,
                mod.hidden_size,
                mod.intermediate_size_per_partition,
                geo,
                tile_e=te,
                max_decode_tokens=getattr(mod, "_xts_max_decode_tokens", None),
            )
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
    """Bind GCC16 Zen4 MOE_MXFP4 engine (or GPU Marlin MXFP4 for MTP when enabled)."""
    E = int(layer.num_local_experts)
    H = int(layer.hidden_size)
    I = int(layer.intermediate_size_per_partition)
    K = int(layer.top_k)
    rc = getattr(layer, "moe_runner_config", None)
    swiglu_limit = float(getattr(rc, "swiglu_limit", None) or getattr(layer, "swiglu_clamp_limit", None) or 0.0)
    layer_name = getattr(layer, "layer_name", "")

    if os.environ.get("XTS_HOT_MTP_GPU", "0") == "1" and "mtp" in layer_name.lower():
        from sglang.srt.layers.quantization.marlin_utils_fp4 import (
            prepare_moe_mxfp4_layer_for_marlin,
        )

        dev = torch.device(f"cuda:{torch.cuda.current_device()}")
        for pname in ("w13_weight", "w2_weight", "w13_weight_scale_inv", "w2_weight_scale_inv"):
            p = getattr(layer, pname)
            p.data = p.data.to(device=dev).contiguous()
        layer.orig_dtype = torch.bfloat16
        prepare_moe_mxfp4_layer_for_marlin(layer)
        layer._xts_is_mtp_gpu = True
        layer._xts_swiglu_limit = swiglu_limit
        layer._xts_cpu_moe_engine = None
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
    cfg.max_batch_size = max(int(os.environ.get("XTS_CPU_MAX_BATCH", "512")), max_dec)
    cfg.max_num_seqs = 128
    cfg.stride = 32
    cfg.group_min_len = 10
    cfg.group_max_len = 640
    cfg.groupN = 1
    cfg.groupK = 32
    cfg.activation_type = 0
    cfg.swiglu_limit = swiglu_limit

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

    if os.environ.get("XTS_RELEASE_SOURCE", "1") != "0":
        for pname in ("w13_weight", "w2_weight", "w13_weight_scale_inv", "w2_weight_scale_inv"):
            p = getattr(layer, pname)
            p.data = torch.empty(0, dtype=p.data.dtype, device="cpu")


# ---------------------------------------------------------------------------
# Forward Dispatch: Decode (CPU Zen4) vs Prefill (Tile-Ring GPU) vs MTP GPU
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


def _fill_tile_slot(
    slot_tensors: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    st: _DeviceRingState,
    eng,
    geo: dict,
    e0: int,
    e1: int,
    H: int,
    I: int,
) -> None:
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


def _gpu_prefill_tile_ring(
    layer: torch.nn.Module,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    routed_scale: float,
) -> torch.Tensor:
    T, H = int(hidden_states.shape[0]), int(layer.hidden_size)
    E = int(layer.num_local_experts)
    I = int(layer.intermediate_size_per_partition)
    K = int(topk_ids.shape[1])
    eng = layer._xts_cpu_moe_engine
    geo = layer._xts_shard_geo
    device = hidden_states.device
    dev_idx = device.index or 0

    st = _DEVICE_STATES.get(dev_idx)
    te_req = min(tile_experts_count(), E)
    if st is None or st.tile_e < te_req or st.hidden_size != H or st.inter_size != I:
        st = prealloc_tile_ring(
            device, H, I, geo, tile_e=te_req, max_decode_tokens=getattr(layer, "_xts_max_decode_tokens", None)
        )

    te = min(st.tile_e, E)
    tiles = [(e0, min(e0 + te, E)) for e0 in range(0, E, te)]
    nslots = st.nslots

    x_bf16 = hidden_states.contiguous()
    flat_ids = topk_ids.reshape(-1)
    valid_flat = (flat_ids >= 0) & (flat_ids < E)
    safe_ids = torch.where(valid_flat, flat_ids, E)
    flat_wts = torch.where(valid_flat, topk_weights.reshape(-1).float(), 0.0)
    order = torch.argsort(safe_ids, stable=True)
    tok_all = (order // K).to(torch.int32).contiguous()
    wts_all = flat_wts[order].contiguous()
    counts = torch.bincount(safe_ids, minlength=E + 1)[:E]
    seg_start = torch.empty((E + 1,), dtype=torch.int32, device=device)
    seg_start[0] = 0
    seg_start[1:] = counts.cumsum(0).to(torch.int32)

    if st.prefill_out_f32 is None or st.prefill_out_f32.shape[0] < T:
        st.prefill_out_f32 = torch.empty((T, H), dtype=torch.float32, device=device)
    out_f32 = st.prefill_out_f32[:T]
    out_f32.zero_()

    bounds = seg_start.tolist()
    max_tile_rows = max((bounds[e1] - bounds[e0] for e0, e1 in tiles), default=0)
    if max_tile_rows == 0:
        return hidden_states.new_zeros((T, H))

    if st.prefill_inter_bf16 is None or st.prefill_inter_bf16.shape[0] < max_tile_rows:
        st.prefill_inter_bf16 = torch.empty(
            (max_tile_rows, 2 * I), dtype=torch.bfloat16, device=device
        )

    BM = int(os.environ.get("XTS_GPF_BM", "64"))
    BN = int(os.environ.get("XTS_GPF_BN", "64"))
    BK = int(os.environ.get("XTS_GPF_BK", "64"))
    BH = int(os.environ.get("XTS_GPF_BH", "64"))
    NS = int(os.environ.get("XTS_GPF_STAGES", "2"))
    NW = int(os.environ.get("XTS_GPF_WARPS", "4"))
    limit = float(getattr(layer, "_xts_swiglu_limit", 0.0) or 0.0)

    cur = torch.cuda.current_stream(device)
    free: List[Optional[torch.cuda.Event]] = [None] * nslots
    ready: List[Optional[torch.cuda.Event]] = [None] * nslots

    def _issue(idx: int) -> None:
        s = idx % nslots
        e0, e1 = tiles[idx]
        if free[s] is not None:
            st.side_stream.wait_event(free[s])
        with torch.cuda.stream(st.side_stream):
            _fill_tile_slot(st.ring[s], st, eng, geo, e0, e1, H, I)
            ev = torch.cuda.Event()
            ev.record(st.side_stream)
        ready[s] = ev

    _issue(0)
    for i, (e0, e1) in enumerate(tiles):
        s = i % nslots
        if ready[s] is not None:
            cur.wait_event(ready[s])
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
            w13_t = st.ring[s][0][:Et]
            s13_t = st.ring[s][1][:Et]
            w2_t = st.ring[s][2][:Et]
            s2_t = st.ring[s][3][:Et]

            _gate_up_kernel_split[(Et, triton.cdiv(2 * I, BN))](
                x_bf16,
                int(x_bf16.stride(0)),
                tok_local,
                seg_local,
                w13_t,
                int(w13_t.stride(1)),
                s13_t,
                int(s13_t.stride(1)),
                inter_local,
                int(inter_local.stride(0)),
                int(w13_t.stride(0)),
                int(s13_t.stride(0)),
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
                w2_t,
                int(w2_t.stride(1)),
                s2_t,
                int(s2_t.stride(1)),
                out_f32,
                int(out_f32.stride(0)),
                int(w2_t.stride(0)),
                int(s2_t.stride(0)),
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
        fe.record(cur)
        free[s] = fe
        ready[s] = None

    if routed_scale != 1.0:
        return (out_f32 * routed_scale).to(hidden_states.dtype)
    return out_f32.to(hidden_states.dtype)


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

    out_f32 = getattr(layer, "_xts_decode_out_f32", None)
    if out_f32 is None or out_f32.shape[0] < T:
        dev = hidden_states.device
        dev_st = _DEVICE_STATES.get(dev.index or 0)
        if dev_st is not None and dev_st.decode_out_f32.shape[0] >= T:
            out_f32 = dev_st.decode_out_f32
        else:
            if capturing:
                raise RuntimeError(
                    f"CUDA Graph capture requires preallocated decode buffer >= {T} tokens"
                )
            out_f32 = _get_or_create_decode_buf(dev, max(T, max_dec), H)
            layer._xts_decode_out_f32 = out_f32

    out_view = out_f32[:T]
    h_bf16 = hidden_states.contiguous()
    E = int(layer.num_local_experts)
    valid_ids = (topk_ids >= 0) & (topk_ids < E)
    ids_i32 = torch.where(valid_ids, topk_ids, 0).to(torch.int32).contiguous()
    wts_f32 = torch.where(valid_ids, topk_weights, 0.0).to(torch.float32).contiguous()
    stream_ptr = torch.cuda.current_stream(hidden_states.device).cuda_stream
    layer_id = int(getattr(layer, "layer_id", 0))

    rc = eng.cpu_decode(
        stream_ptr,
        T,
        K,
        h_bf16.data_ptr(),
        ids_i32.data_ptr(),
        wts_f32.data_ptr(),
        out_view.data_ptr(),
        layer_id,
        0,
    )
    if not capturing and int(rc) != 0:
        raise RuntimeError(f"xiaotu_moe.cpu_decode returned error code rc={rc}")

    if routed_scale != 1.0:
        return (out_view * routed_scale).to(hidden_states.dtype)
    return out_view.to(hidden_states.dtype)


def forward_hybrid_moe(
    layer: torch.nn.Module,
    hidden_states: torch.Tensor,
    topk_output,
) -> torch.Tensor:
    """FusedMoE forward replacement dispatching decode/prefill/MTP and TP all-reduce."""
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
    else:
        out = _gpu_prefill_tile_ring(layer, hidden_states, topk_ids, topk_weights, routed_scale)

    if getattr(layer, "reduce_results", False) and (
        getattr(layer, "moe_tp_size", 1) > 1 or getattr(layer, "moe_ep_size", 1) > 1
    ):
        from sglang.srt.distributed import tensor_model_parallel_all_reduce

        out = tensor_model_parallel_all_reduce(out)

    return out
