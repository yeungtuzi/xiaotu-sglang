#!/usr/bin/env python3
"""Step 2: Verify general _is_musa M-aware fallback Triton block-FP8 config on 3 unseen matrix shapes."""

import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
import torch_musa  # noqa: F401
import triton

for _p in ("/opt/py52", "/h/sgl-musa-0516/python"):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import sglang.srt.layers.quantization.fp8_utils as fp8_utils
from sglang.kernels.ops.quantization.fp8_kernel import (
    _w8a8_block_fp8_matmul,
    prepare_block_fp8_matmul_inputs,
)


UNSEEN_SHAPES = [
    ("unseen_10240x5120", 10240, 5120),
    ("unseen_5120x12288", 5120, 12288),
    ("unseen_28672x4096", 28672, 4096),
]
M_LIST = [4, 8, 16, 32, 64, 128, 256, 512]

OLD_FALLBACK = {
    "BLOCK_SIZE_M": 64,
    "BLOCK_SIZE_N": 128,
    "BLOCK_SIZE_K": 128,
    "GROUP_SIZE_M": 32,
    "num_warps": 4,
    "num_stages": 1,
}


def new_musa_fallback(M: int) -> Dict[str, int]:
    if M <= 64:
        return {
            "BLOCK_SIZE_M": 32,
            "BLOCK_SIZE_N": 32,
            "BLOCK_SIZE_K": 128,
            "GROUP_SIZE_M": 1 if M <= 32 else 8,
            "num_warps": 4,
            "num_stages": 1,
        }
    return {
        "BLOCK_SIZE_M": 64,
        "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 128,
        "GROUP_SIZE_M": 8,
        "num_warps": 8,
        "num_stages": 1,
    }


def _run_kernel(q_in, w_fp8, x_s, w_s, C, M, N, K, cfg) -> torch.Tensor:
    needs_masking = bool(K % cfg["BLOCK_SIZE_K"] != 0)
    grid = (triton.cdiv(M, cfg["BLOCK_SIZE_M"]) * triton.cdiv(N, cfg["BLOCK_SIZE_N"]),)
    _w8a8_block_fp8_matmul[grid](
        q_in, w_fp8, C, x_s, w_s, M, N, K, 128, 128,
        q_in.stride(-2), q_in.stride(-1),
        w_fp8.stride(1), w_fp8.stride(0),
        C.stride(-2), C.stride(-1),
        x_s.stride(-2), x_s.stride(-1),
        w_s.stride(1), w_s.stride(0),
        **cfg, needs_masking=needs_masking,
    )
    return C


def _bench_kernel(q_in, w_fp8, x_s, w_s, C, M, N, K, cfg, warmup=10, iters=50) -> float:
    _run_kernel(q_in, w_fp8, x_s, w_s, C, M, N, K, cfg)
    for _ in range(warmup):
        _run_kernel(q_in, w_fp8, x_s, w_s, C, M, N, K, cfg)
    torch.musa.synchronize()
    ev0 = torch.musa.Event(enable_timing=True)
    ev1 = torch.musa.Event(enable_timing=True)
    times_ms: List[float] = []
    for _ in range(iters):
        ev0.record()
        _run_kernel(q_in, w_fp8, x_s, w_s, C, M, N, K, cfg)
        ev1.record()
        torch.musa.synchronize()
        times_ms.append(float(ev0.elapsed_time(ev1)))
    times_ms.sort()
    return times_ms[len(times_ms) // 2] * 1000.0


def main() -> None:
    os.makedirs("/h/qwen38_27b_pr/results", exist_ok=True)
    device = torch.device("musa:0")
    torch.musa.set_device(0)
    torch.manual_seed(7)

    out: Dict[str, Any] = {"device": torch.musa.get_device_name(0), "shapes": {}}
    print(f"{'Shape':<20} | {'M':>4} | {'Old(us)':>8} | {'New(us)':>8} | {'Gain':>7} | {'cos':>8} | {'rel_l2':>8}")
    print("-" * 82)

    for sname, N, K in UNSEEN_SHAPES:
        bN, bK = N // 128, K // 128
        w_true = torch.randn((N, K), dtype=torch.bfloat16, device=device) * 0.02
        w_blocks = w_true.float().view(bN, 128, bK, 128)
        w_scale = (w_blocks.abs().amax(dim=(1, 3)).clamp(min=1e-6) / 448.0).to(torch.float32).contiguous()
        w_fp8 = (w_blocks / w_scale.view(bN, 1, bK, 1)).reshape(N, K).to(torch.float8_e4m3fn).contiguous()
        w_dq = (w_fp8.float().view(bN, 128, bK, 128) * w_scale.view(bN, 1, bK, 1)).reshape(N, K)

        rows: List[Dict[str, Any]] = []
        for M in M_LIST:
            x = (torch.randn((M, K), dtype=torch.bfloat16, device=device) * 0.5).contiguous()
            q_in, x_s = fp8_utils.per_token_group_quant_fp8(x, 128, column_major_scales=False)
            M_i, N_i, K_i, C = prepare_block_fp8_matmul_inputs(q_in, w_fp8, x_s, w_scale, [128, 128], torch.bfloat16)

            new_cfg = new_musa_fallback(M)
            old_us = _bench_kernel(q_in, w_fp8, x_s, w_scale, C, M_i, N_i, K_i, OLD_FALLBACK)
            new_us = _bench_kernel(q_in, w_fp8, x_s, w_scale, C, M_i, N_i, K_i, new_cfg)

            C.zero_()
            _run_kernel(q_in, w_fp8, x_s, w_scale, C, M_i, N_i, K_i, new_cfg)
            torch.musa.synchronize()
            ref = torch.matmul(x.float(), w_dq.t())
            o, r = C.float().reshape(-1), ref.float().reshape(-1)
            cos = float(F.cosine_similarity(o.unsqueeze(0), r.unsqueeze(0)).item())
            rel_l2 = float(torch.linalg.norm(o - r).item() / (torch.linalg.norm(r).item() + 1e-12))
            gain = (old_us - new_us) / old_us * 100.0

            print(f"{sname:<20} | {M:4d} | {old_us:8.1f} | {new_us:8.1f} | {gain:6.1f}% | {cos:8.5f} | {rel_l2:8.5f}")
            rows.append({
                "M": M,
                "old_us": round(old_us, 2),
                "new_us": round(new_us, 2),
                "gain_pct": round(gain, 2),
                "new_cfg": new_cfg,
                "cos_sim": round(cos, 6),
                "rel_l2": round(rel_l2, 6),
                "acc_ok": (cos >= 0.9995 and rel_l2 <= 0.03),
            })

        out["shapes"][sname] = {"N": N, "K": K, "rows": rows}
        del w_true, w_blocks, w_scale, w_fp8, w_dq
        torch.musa.empty_cache()

    out_path = "/h/qwen38_27b_pr/results/p1a_fp8_fallback_unseen.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
