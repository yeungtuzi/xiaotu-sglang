"""Full-rank W4A16 NVFP4 (4/6-MSE) private draft LM head for DSpark on SM80 (A100).

Adapted from XTier v0.2.5 (`draft_lmhead_fp4.py`) for SM80 Ampere using SGLang's
existing Marlin FP4 linear path (`gptq_marlin_repack` + `apply_fp4_marlin_linear`,
already proven on A100 in `a100/sm80_qwen4_opt.py`).

Crucially, `lm_head.weight` (BF16) is NEVER modified: the quantized NVFP4 copy
is stored on `lm_head._xts_draft_nvfp4_head` and invoked ONLY by DSpark's
`project_through_lm_head(...)`, guaranteeing strict TVD=0 on target verification.
"""
from __future__ import annotations

import logging
import os
from typing import Dict, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

_FP8_E4M3_MAX = 448.0
_NVFP4_THRESHOLDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_E2M1_POS_LUT = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_MARLIN_WORKSPACES: Dict[torch.device, torch.Tensor] = {}


def is_draft_lmhead_fp4_enabled() -> bool:
    return os.environ.get("XTS_DSPARK_DRAFT_LMHEAD_FP4", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
        "",
    )


def configured_4over6_mode() -> str:
    raw = os.environ.get("XTS_DSPARK_DRAFT_LMHEAD_FP4_4OVER6", "mse").strip().lower()
    if raw in ("0", "off", "false", "none"):
        return "off"
    if raw == "mae":
        return "mae"
    return "mse"


def _quantize_block_candidate(
    wg: torch.Tensor,
    bmax: torch.Tensor,
    gs_f32: torch.Tensor,
    max_level: float,
    e2m1_lut: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    raw_sf = (bmax / (max_level * gs_f32)).clamp(max=_FP8_E4M3_MAX)
    sf_chunk = raw_sf.to(torch.float8_e4m3fn)
    eff_sc = (sf_chunk.float() * gs_f32).clamp_min(1e-12)
    v = wg / eff_sc
    neg = (v < 0).to(torch.uint8) << 3
    av = v.abs()
    code = torch.zeros_like(neg)
    for thr in _NVFP4_THRESHOLDS:
        code += (av >= thr).to(torch.uint8)
    nibble = neg | code
    mag_hat = e2m1_lut[code.long()]
    w_hat = torch.where((neg != 0), -mag_hat, mag_hat) * eff_sc
    return nibble, sf_chunk, w_hat


@torch.no_grad()
def quantize_2d_to_nvfp4_4over6(
    weight: torch.Tensor,
    *,
    err_mode: str = "mse",
    chunk_rows: int = 8192,
    target_device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize BF16/FP16/FP32 [N, K] tensor to NVFP4 with optional per-block 4/6 selection.

    Returns ``(q_u8 [N, K//2], sf_e4m3 [N, K//16], global_scale)``.
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(weight.shape)}")
    n, k = int(weight.shape[0]), int(weight.shape[1])
    if k % 16 != 0:
        raise ValueError(f"K={k} must be divisible by 16 for NVFP4")
    mode = (err_mode or "off").strip().lower()
    if mode in ("0", "none", "false"):
        mode = "off"
    dev = target_device if target_device is not None else weight.device

    amax_all = torch.tensor(0.0, device=dev, dtype=torch.float32)
    for n0 in range(0, n, chunk_rows):
        n1 = min(n0 + chunk_rows, n)
        wc = weight[n0:n1].to(device=dev, non_blocking=False)
        amax_all = torch.maximum(amax_all, wc.abs().max().float())
    gs_f32 = (amax_all / (_FP8_E4M3_MAX * 6.0)).clamp_min(1e-12)

    q_u8 = torch.empty((n, k // 2), dtype=torch.uint8, device=dev)
    sf_e4m3 = torch.empty((n, k // 16), dtype=torch.float8_e4m3fn, device=dev)
    e2m1_lut = torch.tensor(_E2M1_POS_LUT, dtype=torch.float32, device=dev)

    for n0 in range(0, n, chunk_rows):
        n1 = min(n0 + chunk_rows, n)
        wg = weight[n0:n1].to(device=dev, non_blocking=False).detach().float().view(n1 - n0, k // 16, 16)
        bmax = wg.abs().amax(dim=2, keepdim=True)

        nib6, sf6, what6 = _quantize_block_candidate(wg, bmax, gs_f32, 6.0, e2m1_lut)
        if mode in ("mse", "mae"):
            nib4, sf4, what4 = _quantize_block_candidate(wg, bmax, gs_f32, 4.0, e2m1_lut)
            if mode == "mse":
                err6 = (wg - what6).square().mean(dim=2)
                err4 = (wg - what4).square().mean(dim=2)
            else:
                err6 = (wg - what6).abs().mean(dim=2)
                err4 = (wg - what4).abs().mean(dim=2)
            use4 = err4 < err6
            nibble = torch.where(use4.unsqueeze(2), nib4, nib6)
            sf_chunk = torch.where(use4.unsqueeze(2), sf4, sf6)
        else:
            nibble = nib6
            sf_chunk = sf6

        pairs = nibble.view(n1 - n0, k // 2, 2)
        q_u8[n0:n1] = pairs[..., 0] | (pairs[..., 1] << 4)
        sf_e4m3[n0:n1] = sf_chunk.squeeze(2)

    out_dtype = weight.dtype if weight.dtype in (torch.bfloat16, torch.float16) else torch.float32
    return q_u8, sf_e4m3, gs_f32.to(out_dtype)


def dequantize_nvfp4_2d(
    q_u8: torch.Tensor,
    sf_e4m3: torch.Tensor,
    global_scale: torch.Tensor,
) -> torch.Tensor:
    """Dequantize serialized NVFP4 (uint8 [N, K//2], e4m3 [N, K//16], scale2) to FP32 [N, K]."""
    n, k_half = int(q_u8.shape[0]), int(q_u8.shape[1])
    k = k_half * 2
    lo = q_u8 & 0xF
    hi = (q_u8 >> 4) & 0xF
    nib = torch.stack((lo, hi), dim=-1).view(n, k // 16, 16)
    neg = (nib & 0x8) != 0
    mag = (nib & 0x7).long()
    e2m1_lut = torch.tensor(_E2M1_POS_LUT, dtype=torch.float32, device=q_u8.device)
    vals = torch.where(neg, -e2m1_lut[mag], e2m1_lut[mag])
    eff_sc = sf_e4m3.float().unsqueeze(2) * global_scale.float()
    return (vals * eff_sc).view(n, k)


def _get_marlin_workspace(device: torch.device, marlin_make_workspace) -> torch.Tensor:
    ws = _MARLIN_WORKSPACES.get(device)
    if ws is None or ws.device != device:
        ws = marlin_make_workspace(device, max_blocks_per_sm=4)
        _MARLIN_WORKSPACES[device] = ws
    return ws


class _Sm80DraftNvFp4Head:
    """Callable private NVFP4 Marlin projection attached to target `lm_head`."""

    def __init__(
        self,
        *,
        marlin_qweight: torch.Tensor,
        marlin_scales: torch.Tensor,
        global_scale: torch.Tensor,
        size_n: int,
        size_k: int,
        orig_dtype: torch.dtype,
        apply_fp4_marlin_linear,
        marlin_make_workspace,
    ) -> None:
        self.marlin_qweight = marlin_qweight
        self.marlin_scales = marlin_scales
        self.global_scale = global_scale
        self.size_n = int(size_n)
        self.size_k = int(size_k)
        self.orig_dtype = orig_dtype
        self._apply = apply_fp4_marlin_linear
        self._make_ws = marlin_make_workspace

    def __call__(self, hidden: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden.shape
        x_2d = hidden.reshape(-1, self.size_k)
        if x_2d.shape[0] == 0:
            return torch.empty((*orig_shape[:-1], self.size_n), dtype=self.orig_dtype, device=x_2d.device)
        if x_2d.dtype != self.orig_dtype:
            x_2d = x_2d.to(self.orig_dtype)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        ws = _get_marlin_workspace(x_2d.device, self._make_ws)
        out = self._apply(
            input=x_2d,
            weight=self.marlin_qweight,
            weight_scale=self.marlin_scales,
            weight_global_scale=self.global_scale,
            workspace=ws,
            size_n=self.size_n,
            size_k=self.size_k,
            bias=None,
            use_fp32_reduce=True,
        )
        return out.reshape(*orig_shape[:-1], self.size_n)


@torch.no_grad()
def attach_sm80_nvfp4_draft_lm_head(
    lm_head,
    *,
    err_mode: Optional[str] = None,
) -> bool:
    """Attach private SM80 W4A16 NVFP4 (4/6-MSE) head onto `lm_head` without modifying target weight."""
    if not is_draft_lmhead_fp4_enabled() or lm_head is None:
        return False
    if getattr(lm_head, "_xts_draft_nvfp4_head", None) is not None:
        return True
    weight = getattr(lm_head, "weight", None)
    if weight is None or not weight.is_cuda or weight.ndim != 2:
        return False
    if weight.dtype not in (torch.bfloat16, torch.float16):
        return False
    major, _ = torch.cuda.get_device_capability(weight.device)
    if major < 8:
        return False
    n, k = int(weight.shape[0]), int(weight.shape[1])
    if n % 64 != 0 or k % 128 != 0:
        logger.warning(
            "[xts-draft-lmhead-fp4] skipped incompatible shape (%d, %d); requires N%%64==0, K%%128==0",
            n,
            k,
        )
        return False

    mode = configured_4over6_mode() if err_mode is None else err_mode.strip().lower()
    try:
        from sglang.kernels.ops.quantization.gptq_marlin_repack import gptq_marlin_repack
        from sglang.srt.layers.quantization.marlin_utils import (
            marlin_make_workspace,
            marlin_permute_scales,
        )
        from sglang.srt.layers.quantization.marlin_utils_fp4 import (
            apply_fp4_marlin_linear,
            nvfp4_marlin_process_global_scale,
            nvfp4_marlin_process_scales,
        )

        dev = weight.device
        orig_dtype = weight.dtype
        q_u8, sf_e4m3, gs = quantize_2d_to_nvfp4_4over6(
            weight.data, err_mode=mode, chunk_rows=16384, target_device=dev
        )
        q_i32 = q_u8.view(torch.int32).T.contiguous()
        del q_u8
        perm = torch.empty(0, dtype=torch.int, device=dev)
        marlin_qweight = gptq_marlin_repack(
            b_q_weight=q_i32,
            perm=perm,
            size_k=k,
            size_n=n,
            num_bits=4,
        )
        del q_i32
        marlin_scales = marlin_permute_scales(
            s=sf_e4m3.T.contiguous().to(orig_dtype),
            size_k=k,
            size_n=n,
            group_size=16,
        )
        del sf_e4m3
        marlin_scales = nvfp4_marlin_process_scales(marlin_scales).contiguous()
        marlin_gs = nvfp4_marlin_process_global_scale(gs.to(orig_dtype)).contiguous()
        del gs
        lm_head._xts_draft_nvfp4_head = _Sm80DraftNvFp4Head(
            marlin_qweight=marlin_qweight,
            marlin_scales=marlin_scales,
            global_scale=marlin_gs,
            size_n=n,
            size_k=k,
            orig_dtype=orig_dtype,
            apply_fp4_marlin_linear=apply_fp4_marlin_linear,
            marlin_make_workspace=marlin_make_workspace,
        )
        nbytes = (
            marlin_qweight.numel() * marlin_qweight.element_size()
            + marlin_scales.numel() * marlin_scales.element_size()
            + marlin_gs.numel() * marlin_gs.element_size()
        )
        logger.info(
            "[xts-draft-lmhead-fp4] attached SM80 W4A16 NVFP4 (4/6-%s) draft head %s (%.1f MiB vs %.1f MiB %s)",
            mode,
            (n, k),
            nbytes / (1024**2),
            (n * k * weight.element_size()) / (1024**2),
            orig_dtype,
        )
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "[xts-draft-lmhead-fp4] unavailable (%s); falling back to target lm_head",
            exc,
        )
        return False


def project_draft_lm_head(hidden: torch.Tensor, lm_head) -> Optional[torch.Tensor]:
    """Project hidden states through private NVFP4 draft head when attached, else return None."""
    head_fn = getattr(lm_head, "_xts_draft_nvfp4_head", None)
    if head_fn is None:
        return None
    return head_fn(hidden)
