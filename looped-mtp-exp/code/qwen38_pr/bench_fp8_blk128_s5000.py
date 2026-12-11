#!/usr/bin/env python3
"""Step 0.0: MTT S5000 Block-[128,128] FP8 Kernel Microbenchmark for Qwen/Qwen3.8-27B-FP8."""

import inspect
import json
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
import torch_musa  # noqa: F401

for _p in ("/opt/py52", "/h/sgl-musa-0516/python"):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import sgl_kernel
import sglang.srt.layers.quantization.fp8_utils as fp8_utils


SHAPES = [
    ("gate_up_proj", 34816, 5120),
    ("down_proj", 5120, 17408),
    ("full_attn_qkv", 14336, 5120),
]

M_LIST = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 128, 256, 512]


def _compute_metrics(out: torch.Tensor, ref: torch.Tensor) -> Tuple[float, float]:
    out_f = out.float().reshape(-1)
    ref_f = ref.float().reshape(-1)
    cos = float(F.cosine_similarity(out_f.unsqueeze(0), ref_f.unsqueeze(0)).item())
    rel_l2 = float(torch.linalg.norm(out_f - ref_f).item() / (torch.linalg.norm(ref_f).item() + 1e-12))
    return cos, rel_l2


def _bench_fn(
    fn: Callable[[], torch.Tensor],
    warmup: int = 10,
    iters: int = 50,
    slow_threshold_ms: float = 50.0,
) -> Dict[str, Any]:
    try:
        # 1st call warms up JIT/Triton caches without counting compile time.
        _ = fn()
        torch.musa.synchronize()
        t0 = time.perf_counter()
        out = fn()
        torch.musa.synchronize()
        probe_ms = (time.perf_counter() - t0) * 1000.0
    except Exception as exc:
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

    if probe_ms > slow_threshold_ms:
        # Run 3 quick probes if not absurdly slow (>250ms), else abort immediately
        if probe_ms > 250.0:
            return {
                "status": "slow_abort",
                "lat_us": probe_ms * 1000.0,
                "out_sample": out,
                "note": f"probe={probe_ms:.1f}ms > 250ms",
            }
        iters_eff = 5
        warmup_eff = 2
    else:
        iters_eff = iters
        warmup_eff = warmup

    for _ in range(warmup_eff):
        out = fn()
    torch.musa.synchronize()

    use_events = hasattr(torch.musa, "Event")
    if use_events:
        start_ev = torch.musa.Event(enable_timing=True)
        end_ev = torch.musa.Event(enable_timing=True)
        times_ms: List[float] = []
        for _ in range(iters_eff):
            start_ev.record()
            out = fn()
            end_ev.record()
            torch.musa.synchronize()
            times_ms.append(float(start_ev.elapsed_time(end_ev)))
        times_ms.sort()
        mean_ms = sum(times_ms) / len(times_ms)
        median_ms = times_ms[len(times_ms) // 2]
    else:
        torch.musa.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters_eff):
            out = fn()
        torch.musa.synchronize()
        mean_ms = ((time.perf_counter() - t0) * 1000.0) / iters_eff
        median_ms = mean_ms

    return {
        "status": "slow_warning" if probe_ms > slow_threshold_ms else "ok",
        "lat_us": median_ms * 1000.0,
        "mean_us": mean_ms * 1000.0,
        "out_sample": out,
    }


def _bandwidth_and_tflops(M: int, N: int, K: int, lat_us: float, is_bf16_weight: bool) -> Tuple[float, float]:
    sec = lat_us * 1e-6
    tflops = (2.0 * M * N * K) / sec / 1e12
    if is_bf16_weight:
        total_bytes = M * K * 2 + N * K * 2 + M * N * 2
    else:
        total_bytes = M * K * 2 + N * K * 1 + (N // 128) * (K // 128) * 4 + M * N * 2
    gbps = total_bytes / sec / 1e9
    return gbps, tflops


def main() -> None:
    os.makedirs("/h/qwen38_27b_pr/results", exist_ok=True)
    device = torch.device("musa:0")
    torch.musa.set_device(0)
    torch.manual_seed(42)

    fp8_lib = fp8_utils._qfnmx_fp8_gemv_ensure_lib()
    print(f"Device: {torch.musa.get_device_name(0)}")
    print(f"libmp31_fp8_gemv loaded: {fp8_lib is not None}")

    sgl_sig = None
    has_sgl_fp8_bw = hasattr(sgl_kernel, "fp8_blockwise_scaled_mm")
    if has_sgl_fp8_bw:
        try:
            sgl_sig = str(inspect.signature(sgl_kernel.fp8_blockwise_scaled_mm))
        except Exception as e:
            sgl_sig = f"sig_err: {e}"
    print(f"sgl_kernel.fp8_blockwise_scaled_mm present: {has_sgl_fp8_bw}, sig={sgl_sig}")

    report: Dict[str, Any] = {
        "device": torch.musa.get_device_name(0),
        "libmp31_fp8_gemv_loaded": fp8_lib is not None,
        "sgl_kernel_fp8_blockwise_scaled_mm": has_sgl_fp8_bw,
        "sgl_kernel_sig": sgl_sig,
        "shapes": {},
    }

    for shape_name, N, K in SHAPES:
        print(f"\n================ {shape_name} (N={N}, K={K}) ================")
        bN, bK = N // 128, K // 128
        # Build realistic quantized weight from BF16 Gaussian
        w_true = torch.randn((N, K), dtype=torch.bfloat16, device=device) * 0.02
        w_blocks = w_true.float().view(bN, 128, bK, 128)
        amax = w_blocks.abs().amax(dim=(1, 3)).clamp(min=1e-6)
        # fp8 e4m3fn max ~ 448
        w_scale = (amax / 448.0).to(torch.float32).contiguous()
        w_q_f32 = (w_blocks / w_scale.view(bN, 1, bK, 1)).reshape(N, K)
        w_fp8 = w_q_f32.to(torch.float8_e4m3fn).contiguous()
        # Dequantized BF16 weight matching exact fp8*scale value
        w_dq_f32_ref = (w_fp8.float().view(bN, 128, bK, 128) * w_scale.view(bN, 1, bK, 1)).reshape(N, K)
        w_bf16 = w_dq_f32_ref.to(torch.bfloat16).contiguous()

        shape_results: List[Dict[str, Any]] = []
        triton_aborted = False
        sgl_kernel_dead = False

        header = (
            f"{'M':>4} | {'Backend':<28} | {'Status':<11} | {'Lat(us)':>9} | "
            f"{'BW(GB/s)':>8} | {'TFLOPS':>7} | {'cos':>8} | {'rel_l2':>8}"
        )
        print(header)
        print("-" * len(header))

        for M in M_LIST:
            x = (torch.randn((M, K), dtype=torch.bfloat16, device=device) * 0.5).contiguous()
            need_acc = M in (4, 16)
            ref = torch.matmul(x.float(), w_dq_f32_ref.t()) if need_acc else None

            row_entry: Dict[str, Any] = {"M": M, "backends": {}}

            # 1. mp31_fp8_blk128_gemv (only M <= 64)
            if M <= 64 and fp8_lib is not None:
                out_gemv = torch.empty((M, N), dtype=torch.bfloat16, device=device)
                rc_holder = [0]

                def _run_gemv() -> torch.Tensor:
                    rc = fp8_lib.mp31_fp8_blk128_gemv(
                        torch.musa.current_stream().musa_stream,
                        x.data_ptr(),
                        w_fp8.data_ptr(),
                        w_scale.data_ptr(),
                        0,
                        out_gemv.data_ptr(),
                        M,
                        N,
                        K,
                    )
                    rc_holder[0] = int(rc)
                    if rc != 0:
                        raise RuntimeError(f"mp31_fp8_blk128_gemv rc={rc}")
                    return out_gemv

                res = _bench_fn(_run_gemv)
                res["rc"] = rc_holder[0]
            elif M > 64:
                res = {"status": "skipped_m>64"}
            else:
                res = {"status": "no_lib"}
            row_entry["backends"]["mp31_fp8_blk128_gemv"] = _record_and_print(
                M, N, K, "mp31_fp8_blk128_gemv", res, ref, is_bf16_weight=False
            )

            # 2. triton_w8a8_block_fp8_linear (QFNMX_FP8_GEMV=0)
            if not triton_aborted:
                prev_env = os.environ.get("QFNMX_FP8_GEMV")
                os.environ["QFNMX_FP8_GEMV"] = "0"

                def _run_triton() -> torch.Tensor:
                    return fp8_utils.triton_w8a8_block_fp8_linear(
                        x, w_fp8, [128, 128], w_scale, input_scale=None, bias=None
                    )

                res = _bench_fn(_run_triton)
                if prev_env is None:
                    os.environ.pop("QFNMX_FP8_GEMV", None)
                else:
                    os.environ["QFNMX_FP8_GEMV"] = prev_env
                if res["status"] in ("slow_abort", "slow_warning") and res.get("lat_us", 0) > 100000:
                    triton_aborted = True
            else:
                res = {"status": "skipped_slow"}
            row_entry["backends"]["w8a8_block_fp8_matmul_triton"] = _record_and_print(
                M, N, K, "w8a8_block_fp8_matmul_triton", res, ref, is_bf16_weight=False
            )

            # 3. sgl_kernel.fp8_blockwise_scaled_mm
            if has_sgl_fp8_bw and not sgl_kernel_dead:
                def _run_sgl_bw() -> torch.Tensor:
                    q_in, x_s = fp8_utils.per_token_group_quant_fp8(
                        x, 128, column_major_scales=True
                    )
                    # B is [K, N] column-major via w_fp8.t(); Bs is [K//128, N//128] col-major via w_scale.t()
                    return sgl_kernel.fp8_blockwise_scaled_mm(
                        q_in, w_fp8.t(), x_s, w_scale.t(), torch.bfloat16
                    )

                res = _bench_fn(_run_sgl_bw)
                if res["status"] == "error" and ("NotImplementedError" in res["error"] or "musa" in res["error"].lower() or "signature" in res["error"].lower() or "arguments" in res["error"].lower()):
                    sgl_kernel_dead = True
            else:
                res = {"status": "unsupported"}
            row_entry["backends"]["sgl_fp8_blockwise_scaled_mm"] = _record_and_print(
                M, N, K, "sgl_fp8_blockwise_scaled_mm", res, ref, is_bf16_weight=False
            )

            # 4. bf16_linear_ref (pure F.linear)
            def _run_bf16() -> torch.Tensor:
                return F.linear(x, w_bf16)

            res = _bench_fn(_run_bf16)
            row_entry["backends"]["bf16_linear_ref"] = _record_and_print(
                M, N, K, "bf16_linear_ref", res, ref, is_bf16_weight=True
            )

            # 5. dequant_bf16_linear (on-the-fly block-[128,128] dequant + F.linear) for M >= 16
            if M >= 16:
                def _run_dequant_bf16() -> torch.Tensor:
                    w_dq = (
                        w_fp8.to(torch.bfloat16).view(bN, 128, bK, 128)
                        * w_scale.to(torch.bfloat16).view(bN, 1, bK, 1)
                    ).reshape(N, K)
                    return F.linear(x, w_dq)

                res = _bench_fn(_run_dequant_bf16)
            else:
                res = {"status": "skipped_m<16"}
            row_entry["backends"]["dequant_bf16_linear"] = _record_and_print(
                M, N, K, "dequant_bf16_linear", res, ref, is_bf16_weight=False
            )

            shape_results.append(row_entry)

        report["shapes"][shape_name] = {"N": N, "K": K, "rows": shape_results}
        del w_true, w_blocks, amax, w_scale, w_q_f32, w_fp8, w_dq_f32_ref, w_bf16
        torch.musa.empty_cache()

    out_path = "/h/qwen38_27b_pr/results/fp8_blk128_microbench.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved microbench JSON -> {out_path}")


def _record_and_print(
    M: int,
    N: int,
    K: int,
    name: str,
    res: Dict[str, Any],
    ref: Optional[torch.Tensor],
    is_bf16_weight: bool,
) -> Dict[str, Any]:
    out_tensor = res.pop("out_sample", None)
    clean: Dict[str, Any] = {k: v for k, v in res.items()}
    lat_us = clean.get("lat_us")
    cos_str = "-"
    l2_str = "-"
    if ref is not None and out_tensor is not None:
        cos, rel_l2 = _compute_metrics(out_tensor, ref)
        clean["cos_sim"] = cos
        clean["rel_l2"] = rel_l2
        cos_str = f"{cos:.5f}"
        l2_str = f"{rel_l2:.5f}"

    if lat_us is not None:
        gbps, tflops = _bandwidth_and_tflops(M, N, K, lat_us, is_bf16_weight=is_bf16_weight)
        clean["bw_gbps"] = gbps
        clean["tflops"] = tflops
        lat_str = f"{lat_us:9.1f}"
        bw_str = f"{gbps:8.1f}"
        tf_str = f"{tflops:7.2f}"
    else:
        lat_str = "-"
        bw_str = "-"
        tf_str = "-"

    err_note = f" ({clean['error'][:45]})" if "error" in clean else ""
    if clean["status"] in ("ok", "slow_warning", "slow_abort", "error"):
        print(
            f"{M:4d} | {name:<28} | {clean['status']:<11} | {lat_str:>9} | "
            f"{bw_str:>8} | {tf_str:>7} | {cos_str:>8} | {l2_str:>8}{err_note}"
        )
    return clean


if __name__ == "__main__":
    main()
