"""Whole-layer-resident GPU/CPU Hybrid NVFP4 MoE for Qwen3.8-Flash-Next on CUDA (SM120 + portable fallback).

Design invariants:
1. Whole-layer residency ONLY (no hot-expert pool):
   - Layers in `XTS_GPU_RESIDENT_LAYERS` keep their native GPU `ModelOptNvFp4FusedMoEMethod`
     untouched (running native SM120 `sm12x_nvfp4_bf16` W4A16/W4A4 or Marlin/CUTLASS).
   - Non-resident routed NVFP4 MoE layers stay in CPU memory and keep MTP FP8 layers on GPU.
2. Strictly guarantees 4x256K (`1,048,576` tokens) KV cache via `plan_vram_budget`.
3. Decode / CUDA Graph capture (`T < XTS_GPU_PREFILL_MIN_TOKENS` or capturing):
   - Zero `.item()`, `.cpu()`, `synchronize()`, or dynamic host allocs during capture.
   - Calls `xiaotu_moe.MOE_NVFP4.cpu_decode(...)` (groupK=16, folded FP32 block scales).
4. Prefill (`T >= XTS_GPU_PREFILL_MIN_TOKENS`, eager):
   - 2-slot NVFP4 GPU Tile-Ring (~0.33 GiB VRAM) asynchronously H2D-streams raw packed
     NVFP4 weights & FP8 scales and invokes native SM120 `run_moe_w4a16` (or portable
     CUDA dequant GEMM fallback on pre-Blackwell GPUs).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import logging
import os
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

try:
    import torch
except ImportError:  # Allows pure-Python budget/unit tests without torch installed
    torch = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

# Verified constants for nvidia/Qwen3.8-Flash-Next-NVFP4
QWEN38_NUM_LAYERS = 48
QWEN38_NUM_QSA_LAYERS = 12
QWEN38_QSA_KV_HEADS = 2
QWEN38_QSA_HEAD_DIM = 256
QWEN38_NUM_EXPERTS = 512
QWEN38_HIDDEN_SIZE = 2560
QWEN38_MOE_INTER = 640
QWEN38_GROUP_K = 16

# 512 * 3 * 640 * 2560 * (0.5 byte E2M1 + 1/16 byte E4M3 scale) / 1024^3 = 1.318359375 GiB
NVFP4_EXPERT_LAYER_GIB = (
    QWEN38_NUM_EXPERTS
    * 3
    * QWEN38_MOE_INTER
    * QWEN38_HIDDEN_SIZE
    * 0.5625
    / float(1024**3)
)
DENSE_NON_EXPERT_GIB = 10.22
MTP_FP8_EXPERTS_GIB = 2.35
PLE_FP8_GIB = 47.68
# CPU per-offloaded layer: raw NVFP4 weights (1.172 GiB) + raw FP8 block scales (0.146 GiB)
# + FP32 unpacked block scales for xiaotu_moe.MOE_NVFP4 (0.586 GiB)
CPU_LAYER_RAM_GIB = 1.905

_DEFAULT_KV_TOKENS_4X256K = 4 * 262144  # 1,048,576 tokens
_DEVICE_STATES: Dict[int, "_Nvfp4DeviceRingState"] = {}
_XM_MODULE = None


def is_enabled() -> bool:
    return os.environ.get("XTS_CPU_EXPERTS", "0") == "1"


def tile_experts_count() -> int:
    return max(1, int(os.environ.get("XTS_TILE_E", "64")))


def gpu_prefill_min_tokens() -> int:
    return max(1, int(os.environ.get("XTS_GPU_PREFILL_MIN_TOKENS", "64")))


def prefill_mode() -> str:
    mode = os.environ.get("XTS_NVFP4_PREFILL_MODE", "auto").strip().lower()
    return mode if mode in ("auto", "gpu_ring", "cpu") else "auto"


def parse_resident_layers(
    spec: Optional[str],
    num_layers: int = QWEN38_NUM_LAYERS,
    default_auto_count: int = 32,
) -> Set[int]:
    """Parse whole-layer GPU residency specification into a set of layer indices.

    Accepted formats:
      - ``"none"`` or ``"0"`` -> empty set (all layers on CPU)
      - ``"all"`` -> ``{0, ..., num_layers - 1}``
      - ``"auto"`` or ``""`` / ``None`` -> first ``default_auto_count`` layers
      - single integer ``"32"`` -> first 32 layers ``{0..31}``
      - ranges/lists ``"0-23,36-47"`` -> explicit layer IDs
    """
    if spec is None or not str(spec).strip() or str(spec).strip().lower() == "auto":
        count = max(0, min(num_layers, int(default_auto_count)))
        return set(range(count))

    raw = str(spec).strip().lower()
    if raw in ("none", "off"):
        return set()
    if raw == "all":
        return set(range(num_layers))

    if raw.isdigit():
        count = max(0, min(num_layers, int(raw)))
        return set(range(count))

    out: Set[int] = set()
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            lo_s, hi_s = tok.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            if lo > hi:
                raise ValueError(f"Invalid layer range {tok!r} in {spec!r}")
            for idx in range(lo, hi + 1):
                if 0 <= idx < num_layers:
                    out.add(idx)
        else:
            idx = int(tok)
            if 0 <= idx < num_layers:
                out.add(idx)
    return out


def plan_vram_budget(
    vram_gib: float = 95.5,
    kv_mode: str = "bf16",
    kv_tokens: int = _DEFAULT_KV_TOKENS_4X256K,
    enable_mtp: bool = True,
    safety_gib: float = 5.5,
    num_layers: int = QWEN38_NUM_LAYERS,
    tile_experts: int = 64,
    cpu_prefill_ring: bool = True,
) -> Dict[str, Any]:
    """Compute exact VRAM & host-RAM budget guaranteeing `kv_tokens` (default 4x256K).

    Returns a dictionary with `max_resident_layers`, `recommended_resident_layers`,
    `kv_total_gib`, `cpu_moe_ram_gib`, `ple_pinned_ram_gib`, and `fits_kv_target`.
    """
    kv_norm = kv_mode.strip().lower()
    if kv_norm in ("bf16", "bfloat16", "auto"):
        bytes_per_elem = 2.0
        kv_label = "bf16"
    elif kv_norm in ("fp8", "fp8_e4m3", "fp8_e5m2"):
        bytes_per_elem = 1.0
        kv_label = "fp8_e4m3"
    else:
        raise ValueError(f"Unsupported kv_mode={kv_mode!r}; expected bf16 or fp8_e4m3")

    qsa_layers = QWEN38_NUM_QSA_LAYERS + (1 if enable_mtp else 0)
    # 2 (K and V) * num_kv_heads * head_dim * bytes_per_elem
    qsa_kv_gib = (
        qsa_layers
        * 2
        * QWEN38_QSA_KV_HEADS
        * QWEN38_QSA_HEAD_DIM
        * bytes_per_elem
        * float(kv_tokens)
        / float(1024**3)
    )
    # QSA indexer compressed key cache (~0.75 GiB at 1M tokens) + GDN states (~1.8 GiB)
    indexer_gib = 0.75 * (float(kv_tokens) / float(_DEFAULT_KV_TOKENS_4X256K))
    gdn_state_gib = 1.80
    kv_total_gib = qsa_kv_gib + indexer_gib + gdn_state_gib

    tile_ring_gib = (
        2.0 * float(tile_experts) * (NVFP4_EXPERT_LAYER_GIB / float(QWEN38_NUM_EXPERTS))
        if cpu_prefill_ring
        else 0.0
    )
    mtp_gib = MTP_FP8_EXPERTS_GIB if enable_mtp else 0.0
    fixed_gpu_gib = DENSE_NON_EXPERT_GIB + mtp_gib + kv_total_gib + tile_ring_gib + safety_gib

    avail_for_experts = float(vram_gib) - fixed_gpu_gib
    fits_kv = avail_for_experts >= 0.0
    if not fits_kv:
        max_res = 0
        rec_res = 0
    else:
        max_res = min(num_layers, int(avail_for_experts // NVFP4_EXPERT_LAYER_GIB))
        # Leave 2 layers (~2.64 GiB) extra headroom against fragmentation & CUDA Graph buckets
        rec_res = max(0, max_res - 2) if max_res < num_layers else num_layers

    cpu_layers = num_layers - rec_res
    cpu_moe_ram_gib = float(cpu_layers) * CPU_LAYER_RAM_GIB
    gpu_resident_gib = float(rec_res) * NVFP4_EXPERT_LAYER_GIB

    return {
        "vram_gib": round(float(vram_gib), 2),
        "kv_mode": kv_label,
        "kv_tokens": int(kv_tokens),
        "enable_mtp": bool(enable_mtp),
        "fits_kv_target": bool(fits_kv),
        "dense_non_expert_gib": round(DENSE_NON_EXPERT_GIB, 2),
        "mtp_experts_gib": round(mtp_gib, 2),
        "kv_total_gib": round(kv_total_gib, 2),
        "tile_ring_gib": round(tile_ring_gib, 2),
        "safety_gib": round(float(safety_gib), 2),
        "max_resident_layers": int(max_res),
        "recommended_resident_layers": int(rec_res),
        "cpu_offload_layers": int(cpu_layers),
        "gpu_resident_experts_gib": round(gpu_resident_gib, 2),
        "estimated_peak_vram_gib": round(fixed_gpu_gib - safety_gib + gpu_resident_gib, 2),
        "cpu_moe_ram_gib": round(cpu_moe_ram_gib, 2),
        "ple_pinned_ram_gib": round(PLE_FP8_GIB, 2),
        "total_host_ram_pinned_gib": round(cpu_moe_ram_gib + PLE_FP8_GIB + 14.0, 2),
        "total_host_ram_file_mmap_gib": round(cpu_moe_ram_gib + 8.0 + 14.0, 2),
    }


def is_layer_cpu_offloaded(
    layer_id: Optional[int],
    prefix: str,
    quant_method: Any,
) -> bool:
    """Return True iff this FusedMoE layer should be offloaded to CPU NVFP4 hybrid engine."""
    if not is_enabled():
        return False
    if layer_id is None:
        return False
    if "mtp" in (prefix or "").lower():
        return False
    qm_name = type(quant_method).__name__ if quant_method is not None else ""
    if qm_name != "ModelOptNvFp4FusedMoEMethod":
        return False

    kv_mode = os.environ.get("XTS_KV_MODE", "bf16")
    enable_mtp = os.environ.get("XTS_ENABLE_MTP", "1") != "0"
    default_auto = plan_vram_budget(kv_mode=kv_mode, enable_mtp=enable_mtp)[
        "recommended_resident_layers"
    ]
    resident = parse_resident_layers(
        os.environ.get("XTS_GPU_RESIDENT_LAYERS", "auto"),
        default_auto_count=default_auto,
    )
    return int(layer_id) not in resident


def fold_nvfp4_gate_up_scales_for_cpu(s13_f32: Any, gs13_raw: Any) -> Tuple[Any, Any]:
    """Fold asymmetric per-expert gate/up global scales into FP32 block scales for CPU MOE_NVFP4.

    `xiaotu_moe.MOE_NVFP4` applies one scalar `w13_gs[e]` to both gate and up halves.
    When a checkpoint supplies `[E, 2]` (`[gate_gs, up_gs]`), multiplying `gate_gs`
    into `s13[:, :I, :]` and `up_gs` into `s13[:, I:, :]` preserves bit-exact math
    while passing `ones(E)` as `w13_gs`. Works on both NumPy arrays and PyTorch tensors.
    """
    E, n2, _ = s13_f32.shape
    I = n2 // 2
    is_torch = torch is not None and isinstance(s13_f32, torch.Tensor)
    if gs13_raw is None:
        if is_torch:
            return s13_f32, torch.ones(E, dtype=torch.float32)
        import numpy as np

        return s13_f32, np.ones((E,), dtype=np.float32)

    if gs13_raw.ndim >= 2 and gs13_raw.shape[-1] >= 2:
        if is_torch:
            s13_out = s13_f32.clone()
            g_gs = gs13_raw[:, 0].to(torch.float32).reshape(E, 1, 1)
            u_gs = gs13_raw[:, 1].to(torch.float32).reshape(E, 1, 1)
            s13_out[:, :I, :] *= g_gs
            s13_out[:, I:, :] *= u_gs
            return s13_out.contiguous(), torch.ones(E, dtype=torch.float32)
        import numpy as np

        s13_out = np.array(s13_f32, dtype=np.float32, copy=True)
        g_gs = gs13_raw[:, 0].astype(np.float32).reshape(E, 1, 1)
        u_gs = gs13_raw[:, 1].astype(np.float32).reshape(E, 1, 1)
        s13_out[:, :I, :] *= g_gs
        s13_out[:, I:, :] *= u_gs
        return np.ascontiguousarray(s13_out), np.ones((E,), dtype=np.float32)

    if is_torch:
        gs_vec = gs13_raw.to(torch.float32).reshape(-1)
        if gs_vec.numel() == 1:
            gs_vec = gs_vec.expand(E)
        return s13_f32.contiguous(), gs_vec.contiguous()

    import numpy as np

    gs_vec = np.asarray(gs13_raw, dtype=np.float32).reshape(-1)
    if gs_vec.size == 1:
        gs_vec = np.broadcast_to(gs_vec, (E,)).copy()
    return np.ascontiguousarray(s13_f32), np.ascontiguousarray(gs_vec)


def _fold_sm12x_tile_global_scales(
    gs13_raw: "torch.Tensor",
    gs2_raw: "torch.Tensor",
) -> Tuple["torch.Tensor", "torch.Tensor"]:
    """Exact SM12x global scale fold for a `[Et, ...]` expert tile."""
    Et = gs13_raw.shape[0]

    def _vec(t: "torch.Tensor") -> "torch.Tensor":
        t = t.to(torch.float32).reshape(-1)
        return t.expand(Et) if t.numel() == 1 else t

    if gs13_raw.dim() > 1 and gs13_raw.shape[-1] >= 2:
        gate_gs = gs13_raw[:, 0].to(torch.float32)
        up_gs = gs13_raw[:, 1].to(torch.float32)
        gs13 = gate_gs
        gs2 = _vec(gs2_raw) * torch.where(
            gate_gs > 0, up_gs / gate_gs, torch.ones_like(up_gs)
        )
    else:
        gs13 = _vec(gs13_raw)
        gs2 = _vec(gs2_raw)
    return gs13.contiguous(), gs2.contiguous()


def _load_xiaotu_moe():
    global _XM_MODULE
    if _XM_MODULE is not None:
        return _XM_MODULE
    os.environ.setdefault("XIAOTU_MOE_NO_AUTO_EP", "1")
    # CRITICAL: Must prevent stale graph-bucket padding sizes on CPU async decode!
    os.environ.setdefault("XIAOTU_MOE_ASYNC_NOCAPTURE", "1")
    xm_path = os.environ.get("XTS_XIAOTU_MOE_PATH", "").strip()
    if xm_path:
        xm_path = os.path.expanduser(xm_path)
        if xm_path not in sys.path:
            sys.path.insert(0, xm_path)
    import xiaotu_moe as xm  # noqa: E402

    _XM_MODULE = xm
    logger.info(
        "[xts-nvfp4] Loaded xiaotu_moe (%s) from %s",
        getattr(xm, "__variant__", getattr(xm, "_VARIANT", "unknown")),
        getattr(xm, "__file__", "<builtin>"),
    )
    return xm


class _TorchNvfp4CpuFallbackEngine:
    """Pure-PyTorch CPU reference engine (used only when XTS_NVFP4_CPU_BACKEND=torch)."""

    def __init__(
        self,
        w13_u8: "torch.Tensor",
        w2_u8: "torch.Tensor",
        s13_f32: "torch.Tensor",
        s2_f32: "torch.Tensor",
        gs13_f32: "torch.Tensor",
        gs2_f32: "torch.Tensor",
    ) -> None:
        self.w13_u8 = w13_u8
        self.w2_u8 = w2_u8
        self.s13_f32 = s13_f32
        self.s2_f32 = s2_f32
        self.gs13_f32 = gs13_f32
        self.gs2_f32 = gs2_f32
        self._e2m1_lut = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
            dtype=torch.float32,
        )

    def _dequant_expert(self, w_u8: "torch.Tensor", s_f32: "torch.Tensor", gs: float) -> "torch.Tensor":
        lo = self._e2m1_lut[(w_u8 & 0x0F).to(torch.long)]
        hi = self._e2m1_lut[((w_u8 >> 4) & 0x0F).to(torch.long)]
        w = torch.stack([lo, hi], dim=-1).reshape(w_u8.shape[0], w_u8.shape[1] * 2)
        w = w.view(w.shape[0], -1, QWEN38_GROUP_K) * s_f32.unsqueeze(-1)
        return (w.reshape(w_u8.shape[0], -1) * float(gs)).to(torch.float32)

    def run_eager(
        self,
        x_bf16: "torch.Tensor",
        topk_ids: "torch.Tensor",
        topk_weights: "torch.Tensor",
    ) -> "torch.Tensor":
        T, H = x_bf16.shape
        I = self.w2_u8.shape[2] * 2
        x_cpu = x_bf16.detach().to("cpu", dtype=torch.float32)
        ids_cpu = topk_ids.detach().to("cpu")
        wts_cpu = topk_weights.detach().to("cpu", dtype=torch.float32)
        out = torch.zeros((T, H), dtype=torch.float32)
        for ti in range(T):
            xt = x_cpu[ti]
            for ki in range(ids_cpu.shape[1]):
                eid = int(ids_cpu[ti, ki])
                wt = float(wts_cpu[ti, ki])
                if wt == 0.0 or eid < 0 or eid >= self.w13_u8.shape[0]:
                    continue
                w13 = self._dequant_expert(self.w13_u8[eid], self.s13_f32[eid], float(self.gs13_f32[eid]))
                w2 = self._dequant_expert(self.w2_u8[eid], self.s2_f32[eid], float(self.gs2_f32[eid]))
                gu = torch.matmul(w13, xt)
                act = torch.nn.functional.silu(gu[:I]) * gu[I:]
                out[ti] += wt * torch.matmul(w2, act)
        return out.to(device=x_bf16.device)


def attach_nvfp4_cpu_moe_engine(layer: "torch.nn.Module") -> None:
    """Attach CPU `xiaotu_moe.MOE_NVFP4` engine & release GPU VRAM for offloaded layer."""
    if torch is None:
        raise RuntimeError("PyTorch is required to attach CPU NVFP4 MoE engine")

    E, n2, half_H = layer.w13_weight.shape
    H = half_H * 2
    I = n2 // 2
    rc = getattr(layer, "moe_runner_config", None)
    K = int(getattr(layer, "top_k", getattr(rc, "top_k", 10)))
    swiglu_limit = float(getattr(rc, "swiglu_limit", 0.0) or 0.0)
    layer_id = int(getattr(layer, "layer_id", getattr(rc, "layer_id", 0)))

    w13_u8 = layer.w13_weight.data.detach().to("cpu").contiguous().view(torch.uint8)
    w2_u8 = layer.w2_weight.data.detach().to("cpu").contiguous().view(torch.uint8)
    s13_e4m3 = layer.w13_weight_scale.data.detach().to("cpu").contiguous()
    s2_e4m3 = layer.w2_weight_scale.data.detach().to("cpu").contiguous()
    gs13_raw = layer.w13_weight_scale_2.data.detach().to("cpu", dtype=torch.float32).contiguous()
    gs2_raw = layer.w2_weight_scale_2.data.detach().to("cpu", dtype=torch.float32).contiguous()

    s13_f32, w13_gs_cpu = fold_nvfp4_gate_up_scales_for_cpu(
        s13_e4m3.to(torch.float32), gs13_raw
    )
    s2_f32 = s2_e4m3.to(torch.float32).contiguous()
    w2_gs_cpu = gs2_raw.reshape(E).to(torch.float32).contiguous()

    backend = os.environ.get("XTS_NVFP4_CPU_BACKEND", "xiaotu_moe").strip().lower()
    if backend == "torch":
        eng: Any = _TorchNvfp4CpuFallbackEngine(
            w13_u8, w2_u8, s13_f32, s2_f32, w13_gs_cpu, w2_gs_cpu
        )
    else:
        xm = _load_xiaotu_moe()
        max_dec = int(os.environ.get("XTS_MAX_DECODE_TOKENS", "512"))
        cfg = xm.MOEConfigV2()
        cfg.num_processes = 1
        cfg.process_id = 0
        cfg.gpu_id = torch.cuda.current_device() if torch.cuda.is_available() else 0
        cfg.has_gate_proj = True
        cfg.expert_num = E
        cfg.top_k = K
        cfg.hidden_size = H
        cfg.intermediate_size = I
        cfg.max_batch_size = max(int(os.environ.get("XTS_CPU_MAX_BATCH", "2048")), max_dec)
        cfg.max_num_seqs = 16
        cfg.stride = 32
        cfg.group_min_len = 10
        cfg.group_max_len = 640
        cfg.groupN = 1
        cfg.groupK = QWEN38_GROUP_K
        cfg.activation_type = 0
        cfg.swiglu_limit = swiglu_limit
        cfg.use_gpu_prefill = False
        cfg.int8_activation = 0

        eng = xm.MOE_NVFP4(
            cfg,
            w13_u8.data_ptr(),
            w2_u8.data_ptr(),
            s13_f32.data_ptr(),
            s2_f32.data_ptr(),
            w13_gs_cpu.data_ptr(),
            w2_gs_cpu.data_ptr(),
        )
        eng.prepare_decode_buffers(max_dec, K)
        if hasattr(eng, "pin_hostbufs"):
            eng.pin_hostbufs()

    layer._xts_nvfp4_hybrid_engine = eng
    layer._xts_nvfp4_meta = {
        "E": E,
        "H": H,
        "I": I,
        "K": K,
        "layer_id": layer_id,
        "w13_u8": w13_u8,
        "w2_u8": w2_u8,
        "s13_e4m3": s13_e4m3,
        "s2_e4m3": s2_e4m3,
        "s13_u8": s13_e4m3.view(torch.uint8),
        "s2_u8": s2_e4m3.view(torch.uint8),
        "gs13_raw": gs13_raw,
        "gs2_raw": gs2_raw,
        "a13_gs_scalar": getattr(layer, "w13_input_scale", None),
        "a2_gs_scalar": getattr(layer, "w2_input_scale", None),
    }
    layer._xts_nvfp4_keepalive = (
        w13_u8,
        w2_u8,
        s13_e4m3,
        s2_e4m3,
        s13_f32,
        s2_f32,
        w13_gs_cpu,
        w2_gs_cpu,
        gs13_raw,
        gs2_raw,
    )

    if os.environ.get("XTS_RELEASE_SOURCE", "1") != "0":
        for pname in (
            "w13_weight",
            "w2_weight",
            "w13_weight_scale",
            "w2_weight_scale",
            "w13_weight_scale_2",
            "w2_weight_scale_2",
        ):
            p = getattr(layer, pname, None)
            if p is not None and hasattr(p, "data"):
                p.data = torch.empty(0, dtype=p.data.dtype, device="cpu")
        for sname in ("w13_blockscale_swizzled", "w2_blockscale_swizzled"):
            if hasattr(layer, sname):
                setattr(layer, sname, None)


@dataclass
class _Nvfp4Slot:
    w13_u8: "torch.Tensor"
    w2_u8: "torch.Tensor"
    s13_u8: "torch.Tensor"
    s2_u8: "torch.Tensor"
    pin_w13: "torch.Tensor"
    pin_w2: "torch.Tensor"
    pin_s13: "torch.Tensor"
    pin_s2: "torch.Tensor"


@dataclass
class _Nvfp4DeviceRingState:
    device: "torch.device"
    H: int
    I: int
    E: int
    tile_e: int
    max_dec: int
    decode_out_f32: "torch.Tensor"
    slots: List[_Nvfp4Slot] = field(default_factory=list)
    copy_stream: Optional[Any] = None
    h2d_done: List[Any] = field(default_factory=list)
    comp_done: List[Any] = field(default_factory=list)


def _ensure_device_state(layer: "torch.nn.Module", device: "torch.device") -> _Nvfp4DeviceRingState:
    dev_idx = device.index if device.index is not None else 0
    st = _DEVICE_STATES.get(dev_idx)
    if st is not None:
        return st

    meta = layer._xts_nvfp4_meta
    H = int(meta["H"])
    I = int(meta["I"])
    E = int(meta["E"])
    tile_e = min(E, tile_experts_count())
    max_dec = int(os.environ.get("XTS_MAX_DECODE_TOKENS", "512"))
    decode_out_f32 = torch.zeros((max_dec, H), dtype=torch.float32, device=device)

    st = _Nvfp4DeviceRingState(
        device=device,
        H=H,
        I=I,
        E=E,
        tile_e=tile_e,
        max_dec=max_dec,
        decode_out_f32=decode_out_f32,
    )

    if prefill_mode() != "cpu" and device.type == "cuda":
        st.copy_stream = torch.cuda.Stream(device=device)
        for _ in range(2):
            st.slots.append(
                _Nvfp4Slot(
                    w13_u8=torch.empty((tile_e, 2 * I, H // 2), dtype=torch.uint8, device=device),
                    w2_u8=torch.empty((tile_e, H, I // 2), dtype=torch.uint8, device=device),
                    s13_u8=torch.empty((tile_e, 2 * I, H // QWEN38_GROUP_K), dtype=torch.uint8, device=device),
                    s2_u8=torch.empty((tile_e, H, I // QWEN38_GROUP_K), dtype=torch.uint8, device=device),
                    pin_w13=torch.empty((tile_e, 2 * I, H // 2), dtype=torch.uint8, pin_memory=True),
                    pin_w2=torch.empty((tile_e, H, I // 2), dtype=torch.uint8, pin_memory=True),
                    pin_s13=torch.empty((tile_e, 2 * I, H // QWEN38_GROUP_K), dtype=torch.uint8, pin_memory=True),
                    pin_s2=torch.empty((tile_e, H, I // QWEN38_GROUP_K), dtype=torch.uint8, pin_memory=True),
                )
            )
            st.h2d_done.append(torch.cuda.Event())
            st.comp_done.append(torch.cuda.Event())

    _DEVICE_STATES[dev_idx] = st
    return st


def prealloc_nvfp4_tile_ring(model: "torch.nn.Module") -> Optional[_Nvfp4DeviceRingState]:
    """Preallocate shared 2-slot NVFP4 Tile-Ring and decode scratch BEFORE KV pool sizing."""
    if torch is None or not is_enabled():
        return None
    target_layer = None
    offloaded_count = 0
    for mod in model.modules():
        if getattr(mod, "_xts_nvfp4_hybrid_engine", None) is not None:
            offloaded_count += 1
            if target_layer is None:
                target_layer = mod
    if target_layer is None:
        return None

    dev = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    st = _ensure_device_state(target_layer, dev)
    tile_vram_mib = (
        sum(
            s.w13_u8.nbytes + s.w2_u8.nbytes + s.s13_u8.nbytes + s.s2_u8.nbytes
            for s in st.slots
        )
        / float(1024**2)
    )
    logger.info(
        "[xts-nvfp4] Whole-layer hybrid initialized: %d offloaded MoE layers, "
        "tile_e=%d, 2-slot Tile-Ring VRAM=%.1f MiB, prefill_mode=%s",
        offloaded_count,
        st.tile_e,
        tile_vram_mib,
        prefill_mode(),
    )
    return st


def _effective_routed_scaling_factor(layer: "torch.nn.Module") -> float:
    rc = getattr(layer, "moe_runner_config", None)
    scale = getattr(rc, "routed_scaling_factor", None)
    if scale is None or float(scale) == 1.0:
        return 1.0
    if getattr(layer, "should_fuse_routed_scaling_factor_in_topk", False):
        return 1.0
    return float(scale)


def _dequant_nvfp4_tile_torch(
    w_u8: "torch.Tensor",
    s_u8: "torch.Tensor",
    gs: "torch.Tensor",
) -> "torch.Tensor":
    """Portable GPU BF16 dequant fallback for non-SM120 GPUs (A100/H100)."""
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.bfloat16,
        device=w_u8.device,
    )
    Et, rows, half_cols = w_u8.shape
    lo = lut[(w_u8 & 0x0F).to(torch.long)]
    hi = lut[((w_u8 >> 4) & 0x0F).to(torch.long)]
    w = torch.stack([lo, hi], dim=-1).reshape(Et, rows, half_cols * 2)
    s_bf16 = s_u8.view(torch.float8_e4m3fn).to(torch.bfloat16)
    w = w.view(Et, rows, -1, QWEN38_GROUP_K) * s_bf16.unsqueeze(-1)
    return (w.reshape(Et, rows, half_cols * 2).to(torch.float32) * gs.view(Et, 1, 1)).to(
        torch.bfloat16
    )


def _run_prefill_tile_ring(
    layer: "torch.nn.Module",
    st: _Nvfp4DeviceRingState,
    hidden_states: "torch.Tensor",
    topk_ids: "torch.Tensor",
    topk_weights: "torch.Tensor",
) -> "torch.Tensor":
    """Stream NVFP4 expert tiles asynchronously through 2-slot GPU Tile-Ring."""
    meta = layer._xts_nvfp4_meta
    E, H, I = int(meta["E"]), int(meta["H"]), int(meta["I"])
    T = hidden_states.shape[0]
    K = topk_ids.shape[1]
    dev = hidden_states.device
    x_bf16 = hidden_states if hidden_states.dtype == torch.bfloat16 else hidden_states.to(torch.bfloat16)
    ids_i32 = topk_ids.to(torch.int32)
    wts_f32 = topk_weights.to(torch.float32)

    tile_e = st.tile_e
    num_tiles = (E + tile_e - 1) // tile_e
    # Single host check of active tiles in prefill (eager only) to skip empty tiles
    active_tiles: List[Tuple[int, int, int]] = []
    flat_ids = ids_i32.reshape(-1)
    valid_mask = (flat_ids >= 0) & (flat_ids < E)
    if bool(valid_mask.any().item()):
        tile_hits = torch.zeros(num_tiles, dtype=torch.bool, device=dev)
        tile_idx_per_id = torch.div(flat_ids[valid_mask], tile_e, rounding_mode="floor")
        tile_hits.scatter_(0, tile_idx_per_id.to(torch.long), True)
        hit_list = tile_hits.cpu().tolist()
        for tidx, hit in enumerate(hit_list):
            if hit:
                e0 = tidx * tile_e
                active_tiles.append((tidx, e0, min(E, e0 + tile_e)))

    if not active_tiles:
        return torch.zeros((T, H), dtype=hidden_states.dtype, device=dev)

    cap = torch.cuda.get_device_capability(dev)
    use_sm120 = cap[0] >= 12
    if use_sm120:
        from sglang.kernels.ops.moe.sm12x_nvfp4_w4a16_moe import (
            allocate_workspace,
            run_moe_w4a16,
        )
        from sglang.srt.layers.quantization.modelopt_quant import swizzle_blockscale

    w13_cpu = meta["w13_u8"]
    w2_cpu = meta["w2_u8"]
    s13_cpu = meta["s13_u8"]
    s2_cpu = meta["s2_u8"]
    gs13_cpu = meta["gs13_raw"]
    gs2_cpu = meta["gs2_raw"]

    comp_stream = torch.cuda.current_stream(dev)
    copy_stream = st.copy_stream
    out_acc = torch.zeros((T, H), dtype=torch.float32, device=dev)
    tile_out_bf16 = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
    ws_cache: Dict[int, List["torch.Tensor"]] = {}

    def _enqueue_h2d(slot_idx: int, e0: int, e1: int) -> None:
        Et = e1 - e0
        sl = st.slots[slot_idx]
        sl.pin_w13[:Et].copy_(w13_cpu[e0:e1])
        sl.pin_w2[:Et].copy_(w2_cpu[e0:e1])
        sl.pin_s13[:Et].copy_(s13_cpu[e0:e1])
        sl.pin_s2[:Et].copy_(s2_cpu[e0:e1])
        with torch.cuda.stream(copy_stream):
            copy_stream.wait_event(st.comp_done[slot_idx])
            sl.w13_u8[:Et].copy_(sl.pin_w13[:Et], non_blocking=True)
            sl.w2_u8[:Et].copy_(sl.pin_w2[:Et], non_blocking=True)
            sl.s13_u8[:Et].copy_(sl.pin_s13[:Et], non_blocking=True)
            sl.s2_u8[:Et].copy_(sl.pin_s2[:Et], non_blocking=True)
            st.h2d_done[slot_idx].record(copy_stream)

    for sidx in range(2):
        st.comp_done[sidx].record(comp_stream)

    _enqueue_h2d(0, active_tiles[0][1], active_tiles[0][2])

    for i_tile, (_, e0, e1) in enumerate(active_tiles):
        cur_slot = i_tile & 1
        if i_tile + 1 < len(active_tiles):
            _, ne0, ne1 = active_tiles[i_tile + 1]
            _enqueue_h2d(cur_slot ^ 1, ne0, ne1)

        Et = e1 - e0
        sl = st.slots[cur_slot]
        comp_stream.wait_event(st.h2d_done[cur_slot])

        in_tile = (ids_i32 >= e0) & (ids_i32 < e1)
        local_ids = torch.where(in_tile, ids_i32 - e0, Et).to(torch.int32)
        local_wts = torch.where(in_tile, wts_f32, 0.0).to(torch.float32)

        gs13_tile, gs2_tile = _fold_sm12x_tile_global_scales(
            gs13_cpu[e0:e1], gs2_cpu[e0:e1]
        )
        gs13_dev = gs13_tile.to(device=dev)
        gs2_dev = gs2_tile.to(device=dev)

        if use_sm120:
            s13_swz = swizzle_blockscale(
                sl.s13_u8[:Et].view(torch.float8_e4m3fn)
            )
            s2_swz = swizzle_blockscale(
                sl.s2_u8[:Et].view(torch.float8_e4m3fn)
            )
            ws = ws_cache.get(Et)
            if ws is None:
                ws = allocate_workspace(T, H, I, Et, K, True, dev)
                ws_cache[Et] = ws
            run_moe_w4a16(
                x_bf16,
                local_ids,
                local_wts,
                sl.w13_u8[:Et],
                s13_swz,
                gs13_dev,
                sl.w2_u8[:Et],
                s2_swz,
                gs2_dev,
                tile_out_bf16,
                workspace=ws,
            )
            out_acc.add_(tile_out_bf16.to(torch.float32))
        else:
            # Portable CUDA fallback (A100/H100)
            w13_bf16 = _dequant_nvfp4_tile_torch(sl.w13_u8[:Et], sl.s13_u8[:Et], gs13_dev)
            w2_bf16 = _dequant_nvfp4_tile_torch(sl.w2_u8[:Et], sl.s2_u8[:Et], gs2_dev)
            for le in range(Et):
                mask_le = local_ids == le
                if not bool(mask_le.any().item()):
                    continue
                tok_idx, slot_k = torch.nonzero(mask_le, as_tuple=True)
                gu = torch.matmul(x_bf16[tok_idx], w13_bf16[le].t())
                act = torch.nn.functional.silu(gu[:, :I].float()) * gu[:, I:].float()
                y = torch.matmul(act.to(torch.bfloat16), w2_bf16[le].t()).float()
                y *= local_wts[tok_idx, slot_k].unsqueeze(-1)
                out_acc.index_add_(0, tok_idx, y)

        st.comp_done[cur_slot].record(comp_stream)

    return out_acc.to(hidden_states.dtype)


def forward_nvfp4_hybrid_moe(
    layer: "torch.nn.Module",
    hidden_states: "torch.Tensor",
    topk_output: Any,
) -> "torch.Tensor":
    """Dispatch hybrid NVFP4 MoE: CUDA-Graph-safe CPU decode vs 2-slot GPU Tile-Ring prefill."""
    eng = getattr(layer, "_xts_nvfp4_hybrid_engine", None)
    if eng is None:
        raise RuntimeError("forward_nvfp4_hybrid_moe called without attached hybrid engine")

    meta = layer._xts_nvfp4_meta
    E, H = int(meta["E"]), int(meta["H"])
    layer_id = int(meta["layer_id"])
    topk_ids = topk_output.topk_ids
    topk_weights = topk_output.topk_weights
    T = int(hidden_states.shape[0])
    K = int(topk_ids.shape[1])
    routed_scale = _effective_routed_scaling_factor(layer)

    if T == 0:
        return torch.empty_like(hidden_states)

    if isinstance(eng, _TorchNvfp4CpuFallbackEngine):
        out = eng.run_eager(hidden_states, topk_ids, topk_weights)
        if routed_scale != 1.0:
            out = out * routed_scale
        return out.to(hidden_states.dtype)

    dev = hidden_states.device
    st = _ensure_device_state(layer, dev)
    capturing = bool(dev.type == "cuda" and torch.cuda.is_current_stream_capturing())
    use_gpu_ring = (
        dev.type == "cuda"
        and not capturing
        and prefill_mode() != "cpu"
        and T >= gpu_prefill_min_tokens()
    )

    if use_gpu_ring:
        out = _run_prefill_tile_ring(layer, st, hidden_states, topk_ids, topk_weights)
        if routed_scale != 1.0:
            out = (out.float() * routed_scale).to(hidden_states.dtype)
        return out

    # CUDA-Graph-safe CPU Decode path (no .item(), no .cpu(), no host alloc)
    h_bf16 = (
        hidden_states.contiguous()
        if hidden_states.dtype == torch.bfloat16 and hidden_states.is_contiguous()
        else hidden_states.to(torch.bfloat16).contiguous()
    )
    ids_i32 = topk_ids.to(torch.int32)
    valid_ids = (ids_i32 >= 0) & (ids_i32 < E)
    safe_ids = torch.where(valid_ids, ids_i32, 0).contiguous()
    wts_f32 = torch.where(valid_ids, topk_weights.to(torch.float32), 0.0).contiguous()

    if T <= st.max_dec:
        out_view = st.decode_out_f32[:T]
    else:
        if capturing:
            raise RuntimeError(
                f"Capture batch T={T} exceeds XTS_MAX_DECODE_TOKENS={st.max_dec}"
            )
        out_view = torch.empty((T, H), dtype=torch.float32, device=dev)

    stream_ptr = (
        int(torch.cuda.current_stream(dev).cuda_stream) if dev.type == "cuda" else 0
    )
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
        raise RuntimeError(f"xiaotu_moe.MOE_NVFP4.cpu_decode failed with rc={rc}")

    if routed_scale != 1.0:
        return (out_view * routed_scale).to(hidden_states.dtype)
    return out_view.to(hidden_states.dtype)
