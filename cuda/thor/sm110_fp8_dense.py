"""SM110 (Jetson AGX Thor) load-time rowwise FP8 W8A8 dense & LM-head quantization.

On Jetson AGX Thor (sm_110, 20 SMs, 256 GB/s measured LPDDR5X stream bandwidth),
SM120 blockwise-128 CUTLASS GEMM kernels are unavailable while torch._scaled_mm
rowwise FP8 (E4M3 weights, per-token dynamic E4M3 activations) runs at ~95% of
LPDDR5X peak for both decode (M=1..8) and prefill (M>=512):

- 2.02x-2.08x speedup on lm_head [248320, 2048]
- 1.55x-1.84x speedup on linear_attn (in_proj_qkvz, out_proj) and self_attn
  (qkv_proj, o_proj) projections
- 1.45x-1.58x speedup on shared_expert (gate_up_proj, down_proj)
"""

from __future__ import annotations

import logging
import re
from typing import Optional

import torch
from torch import nn

from sglang.srt.layers.quantization.base_config import QuantizeMethodBase
from sglang.srt.layers.quantization.fp8_utils import sglang_per_token_quant_fp8
from sglang.srt.utils.device import is_sm110_supported

logger = logging.getLogger(__name__)

_FP8_E4M3_MAX = 448.0
_DECODER_QKV_RE = re.compile(r"(?:^|\.)layers\.\d+\.(?:self_attn\.)?qkv_proj$")
_DECODER_O_RE = re.compile(r"(?:^|\.)layers\.\d+\.(?:self_attn\.)?o_proj$")


class Sm110Fp8RowwiseLinearMethod(QuantizeMethodBase):
    """Per-token / per-output-channel FP8 W8A8 linear using torch._scaled_mm.

    Stores ``weight`` row-major as ``[N, K]`` ``float8_e4m3fn`` and
    ``weight_channel_scale`` as ``[1, N]`` ``float32``. Passing ``weight.t()``
    satisfies cuBLASLt TN layout with zero weight copy.
    """

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        orig_shape = x.shape
        out_dtype = x.dtype
        n, k = layer.weight.shape
        x_2d = x.reshape(-1, k)
        if x_2d.shape[0] == 0:
            return torch.empty(
                (*orig_shape[:-1], n), dtype=out_dtype, device=x.device
            )
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        q_x, scale_x = sglang_per_token_quant_fp8(x_2d)
        out = torch._scaled_mm(
            q_x,
            layer.weight.t(),
            scale_a=scale_x,
            scale_b=layer.weight_channel_scale,
            out_dtype=out_dtype,
        )
        if bias is not None:
            out = out + bias.to(out.dtype)
        return out.reshape(*orig_shape[:-1], n)


@torch.no_grad()
def quantize_linear_to_fp8_rowwise(
    linear: nn.Module,
    chunk_rows: int = 32768,
) -> bool:
    """Quantize a BF16/FP16 ``nn.Linear``-like module in-place to rowwise FP8."""
    weight = getattr(linear, "weight", None)
    if weight is None or weight.dtype == torch.float8_e4m3fn:
        return False
    if not weight.is_cuda or weight.ndim != 2:
        return False
    if weight.dtype not in (torch.bfloat16, torch.float16):
        logger.warning(
            "SM110 FP8 rowwise skipped: unsupported weight dtype %s",
            weight.dtype,
        )
        return False
    n, k = weight.shape
    if n % 16 != 0 or k % 16 != 0:
        logger.warning(
            "SM110 FP8 rowwise skipped: shape (%d, %d) not 16-aligned", n, k
        )
        return False

    q_all = torch.empty((n, k), dtype=torch.float8_e4m3fn, device=weight.device)
    scale_all = torch.empty((n,), dtype=torch.float32, device=weight.device)
    for n0 in range(0, n, chunk_rows):
        n1 = min(n0 + chunk_rows, n)
        wf = weight[n0:n1].detach().float()
        scales = wf.abs().amax(dim=1).clamp_min(1e-12) / _FP8_E4M3_MAX
        q_all[n0:n1] = (wf / scales.unsqueeze(1)).to(torch.float8_e4m3fn)
        scale_all[n0:n1] = scales
        del wf

    linear.weight = nn.Parameter(q_all.contiguous(), requires_grad=False)
    linear.register_buffer(
        "weight_channel_scale",
        scale_all.view(1, n).contiguous(),
        persistent=False,
    )
    linear.quant_method = Sm110Fp8RowwiseLinearMethod()
    del weight
    return True


@torch.no_grad()
def quantize_lm_head_to_fp8_rowwise_sm110(lm_head: nn.Module) -> bool:
    """Quantize ``lm_head`` to rowwise FP8 on Thor SM110."""
    if not is_sm110_supported():
        return False
    return quantize_linear_to_fp8_rowwise(lm_head, chunk_rows=32768)


@torch.no_grad()
def quantize_qwen4_dense_fp8_sm110(
    model: nn.Module,
    *,
    include_shared_expert: bool = True,
) -> int:
    """Quantize high-traffic BF16 Qwen4 projections on SM110.

    Covers decoder ``linear_attn.{in_proj_qkvz, out_proj}``, full-attention
    ``layers.*.{qkv_proj, o_proj}``, and optionally ``shared_expert``.
    Leaves ``in_proj_ba``, ``indexer.*``, ``mlp.gate``, ``shared_expert_gate``,
    hyper-connections, embeddings, and ``visual.*`` in BF16.
    """
    if not is_sm110_supported():
        return 0

    count = 0
    for name, mod in model.named_modules():
        if name.startswith("visual.") or ".visual." in name:
            continue
        is_target = (
            name.endswith(".linear_attn.in_proj_qkvz")
            or name.endswith(".linear_attn.out_proj")
            or _DECODER_QKV_RE.search(name) is not None
            or _DECODER_O_RE.search(name) is not None
        )
        if is_target:
            if quantize_linear_to_fp8_rowwise(mod):
                count += 1
            continue

        if include_shared_expert and name.endswith(".mlp.shared_expert"):
            if getattr(mod, "_enable_silu_fp4_quant_fusion", False) or getattr(
                mod, "enable_shared_expert_fusion", False
            ):
                continue
            for attr in ("gate_up_proj", "down_proj"):
                sub = getattr(mod, attr, None)
                if sub is not None and quantize_linear_to_fp8_rowwise(sub):
                    count += 1

    return count
