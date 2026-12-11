#!/usr/bin/env python3
"""Step 1.2: Tune MTT_S5000 W8A8 Block-[128,128] FP8 Triton configs for all TP=1 & TP=2 shapes of Qwen/Qwen3.8-27B-FP8."""

import json
import os
import sys
import time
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


TP1_SHAPES = [
    ("tp1_gate_up_proj", 34816, 5120),
    ("tp1_down_proj", 5120, 17408),
    ("tp1_gdn_qkvz", 16384, 5120),
    ("tp1_out_o_proj", 5120, 6144),
    ("tp1_full_attn_qkv", 14336, 5120),
]

TP2_SHAPES = [
    ("tp2_gate_up_proj", 17408, 5120),
    ("tp2_down_proj", 5120, 8704),
    ("tp2_gdn_qkvz", 8192, 5120),
    ("tp2_out_o_proj", 5120, 3072),
    ("tp2_full_attn_qkv", 7168, 5120),
]

ALL_SHAPES = TP1_SHAPES + TP2_SHAPES
M_KEYS = [1, 2, 4, 8, 16, 24, 32, 48, 64, 128, 256, 512]
CONFIG_DIR = "/h/sgl-musa-0516/python/sglang/kernels/ops/quantization/configs"

DEFAULT_CFG = {
    "BLOCK_SIZE_M": 64,
    "BLOCK_SIZE_N": 128,
    "BLOCK_SIZE_K": 128,
    "GROUP_SIZE_M": 32,
    "num_warps": 4,
    "num_stages": 1,
}


def _cfg_key(c: Dict[str, int]) -> Tuple[int, int, int, int, int, int]:
    return (
        c["BLOCK_SIZE_M"],
        c["BLOCK_SIZE_N"],
        c["BLOCK_SIZE_K"],
        c["GROUP_SIZE_M"],
        c["num_warps"],
        c["num_stages"],
    )


def _run_triton_kernel(
    q_in: torch.Tensor,
    w_fp8: torch.Tensor,
    x_s: torch.Tensor,
    w_s: torch.Tensor,
    C: torch.Tensor,
    M: int,
    N: int,
    K: int,
    cfg: Dict[str, int],
) -> torch.Tensor:
    needs_masking = bool(K % cfg["BLOCK_SIZE_K"] != 0)
    grid = (triton.cdiv(M, cfg["BLOCK_SIZE_M"]) * triton.cdiv(N, cfg["BLOCK_SIZE_N"]),)
    _w8a8_block_fp8_matmul[grid](
        q_in,
        w_fp8,
        C,
        x_s,
        w_s,
        M,
        N,
        K,
        128,
        128,
        q_in.stride(-2),
        q_in.stride(-1),
        w_fp8.stride(1),
        w_fp8.stride(0),
        C.stride(-2),
        C.stride(-1),
        x_s.stride(-2),
        x_s.stride(-1),
        w_s.stride(1),
        w_s.stride(0),
        **cfg,
        needs_masking=needs_masking,
    )
    return C


def _bench_kernel(
    q_in: torch.Tensor,
    w_fp8: torch.Tensor,
    x_s: torch.Tensor,
    w_s: torch.Tensor,
    C: torch.Tensor,
    M: int,
    N: int,
    K: int,
    cfg: Dict[str, int],
    warmup: int,
    iters: int,
) -> Optional[float]:
    try:
        # 1st call warms JIT; check sanity
        _run_triton_kernel(q_in, w_fp8, x_s, w_s, C, M, N, K, cfg)
        torch.musa.synchronize()
        for _ in range(warmup):
            _run_triton_kernel(q_in, w_fp8, x_s, w_s, C, M, N, K, cfg)
        torch.musa.synchronize()
        ev0 = torch.musa.Event(enable_timing=True)
        ev1 = torch.musa.Event(enable_timing=True)
        times_ms: List[float] = []
        for _ in range(iters):
            ev0.record()
            _run_triton_kernel(q_in, w_fp8, x_s, w_s, C, M, N, K, cfg)
            ev1.record()
            torch.musa.synchronize()
            times_ms.append(float(ev0.elapsed_time(ev1)))
        times_ms.sort()
        return times_ms[len(times_ms) // 2] * 1000.0
    except Exception:
        return None


def _bench_e2e(fn, warmup: int = 8, iters: int = 40) -> Optional[float]:
    try:
        _ = fn()
        for _ in range(warmup):
            _ = fn()
        torch.musa.synchronize()
        ev0 = torch.musa.Event(enable_timing=True)
        ev1 = torch.musa.Event(enable_timing=True)
        times_ms: List[float] = []
        for _ in range(iters):
            ev0.record()
            _ = fn()
            ev1.record()
            torch.musa.synchronize()
            times_ms.append(float(ev0.elapsed_time(ev1)))
        times_ms.sort()
        return times_ms[len(times_ms) // 2] * 1000.0
    except Exception:
        return None


def _candidate_configs_for_m(M: int) -> List[Dict[str, int]]:
    bms = [16, 32, 64] if M <= 32 else [16, 32, 64]
    if M <= 16:
        bms = [16, 32, 64]
    bns = [32, 64, 128]
    nws = [2, 4, 8]
    cands: List[Dict[str, int]] = []
    seen = set()
    for bm in bms:
        gms = [1] if M <= bm else [1, 8, 32]
        for bn in bns:
            for gm in gms:
                for nw in nws:
                    c = {
                        "BLOCK_SIZE_M": bm,
                        "BLOCK_SIZE_N": bn,
                        "BLOCK_SIZE_K": 128,
                        "GROUP_SIZE_M": gm,
                        "num_warps": nw,
                        "num_stages": 1,
                    }
                    k = _cfg_key(c)
                    if k not in seen:
                        seen.add(k)
                        cands.append(c)
    dk = _cfg_key(DEFAULT_CFG)
    if dk not in seen:
        cands.append(dict(DEFAULT_CFG))
    return cands


def _check_acc(out: torch.Tensor, ref: torch.Tensor) -> Tuple[float, float]:
    o = out.float().reshape(-1)
    r = ref.float().reshape(-1)
    cos = float(F.cosine_similarity(o.unsqueeze(0), r.unsqueeze(0)).item())
    rel_l2 = float(torch.linalg.norm(o - r).item() / (torch.linalg.norm(r).item() + 1e-12))
    return cos, rel_l2


def main() -> None:
    os.makedirs("/h/qwen38_27b_pr/results", exist_ok=True)
    os.makedirs(CONFIG_DIR, exist_ok=True)
    device = torch.device("musa:0")
    torch.musa.set_device(0)
    torch.manual_seed(42)

    dev_name = torch.musa.get_device_name(0).replace(" ", "_")
    print(f"Tuning W8A8 Block FP8 Triton for device_name={dev_name}")
    fp8_lib = fp8_utils._qfnmx_fp8_gemv_ensure_lib()

    full_report: Dict[str, Any] = {
        "device_name": dev_name,
        "written_configs": [],
        "shapes": {},
    }

    for sname, N, K in ALL_SHAPES:
        t_shape0 = time.perf_counter()
        print(f"\n================ Tuning {sname} (N={N}, K={K}) ================")
        bN, bK = N // 128, K // 128
        w_true = torch.randn((N, K), dtype=torch.bfloat16, device=device) * 0.02
        w_blocks = w_true.float().view(bN, 128, bK, 128)
        amax = w_blocks.abs().amax(dim=(1, 3)).clamp(min=1e-6)
        w_scale = (amax / 448.0).to(torch.float32).contiguous()
        w_fp8 = (w_blocks / w_scale.view(bN, 1, bK, 1)).reshape(N, K).to(torch.float8_e4m3fn).contiguous()
        w_dq_f32 = (w_fp8.float().view(bN, 128, bK, 128) * w_scale.view(bN, 1, bK, 1)).reshape(N, K)

        # Stage 1: coarse sweep of base (BM, BN, nw, GM=1) on probe M=[4, 16, 64, 256]
        # Stage 2: refine top configs + full M<=bm vs M>bm GM variants on all M_KEYS
        base_cands = []
        for bm in (16, 32, 64):
            for bn in (16, 32, 64, 128):
                for nw in (2, 4, 8):
                    base_cands.append({
                        "BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": 128,
                        "GROUP_SIZE_M": 1, "num_warps": nw, "num_stages": 1,
                    })

        # Keep valid base configs tested at M=16 and M=256
        top_by_tier: Dict[str, List[Dict[str, int]]] = {"small": [], "mid": [], "large": []}
        for tier_name, probe_m in (("small", 4), ("mid", 16), ("large", 256)):
            x = (torch.randn((probe_m, K), dtype=torch.bfloat16, device=device) * 0.5).contiguous()
            q_in, x_s = fp8_utils.per_token_group_quant_fp8(x, 128, column_major_scales=False)
            M_p, N_p, K_p, C = prepare_block_fp8_matmul_inputs(q_in, w_fp8, x_s, w_scale, [128, 128], torch.bfloat16)
            scored = []
            for cfg in base_cands:
                # For large M also test default GM=32 if bm==64,bn==128
                lat = _bench_kernel(q_in, w_fp8, x_s, w_scale, C, M_p, N_p, K_p, cfg, warmup=3, iters=12)
                if lat is not None:
                    scored.append((lat, cfg))
            scored.sort(key=lambda t: t[0])
            top_by_tier[tier_name] = [c for _, c in scored[:6]]

        # Now evaluate shortlisted candidates + GROUP_SIZE_M variants + DEFAULT_CFG rigorously across all M_KEYS
        tuned_map: Dict[str, Dict[str, int]] = {}
        shape_rows: List[Dict[str, Any]] = []

        print(f"{'M':>4} | {'Def(us)':>8} | {'Best(us)':>8} | {'Gain':>7} | {'E2E_Tri(us)':>11} | {'E2E_GEMV(us)':>12} | {'Winner Config'}")
        print("-" * 105)

        for M in M_KEYS:
            x = (torch.randn((M, K), dtype=torch.bfloat16, device=device) * 0.5).contiguous()
            q_in, x_s = fp8_utils.per_token_group_quant_fp8(x, 128, column_major_scales=False)
            M_i, N_i, K_i, C = prepare_block_fp8_matmul_inputs(q_in, w_fp8, x_s, w_scale, [128, 128], torch.bfloat16)

            if M <= 8:
                pool = top_by_tier["small"] + top_by_tier["mid"][:3]
            elif M <= 64:
                pool = top_by_tier["mid"] + top_by_tier["small"][:3] + top_by_tier["large"][:3]
            else:
                pool = top_by_tier["large"] + top_by_tier["mid"][:3]

            cand_list: List[Dict[str, int]] = []
            seen = set()
            for base_c in pool:
                gms = [1] if M <= base_c["BLOCK_SIZE_M"] else [1, 8, 32]
                for gm in gms:
                    c = {**base_c, "GROUP_SIZE_M": gm}
                    k = _cfg_key(c)
                    if k not in seen:
                        seen.add(k)
                        cand_list.append(c)
            if _cfg_key(DEFAULT_CFG) not in seen:
                cand_list.append(dict(DEFAULT_CFG))

            def_lat = _bench_kernel(q_in, w_fp8, x_s, w_scale, C, M_i, N_i, K_i, DEFAULT_CFG, warmup=8, iters=35)
            best_lat = None
            best_cfg = dict(DEFAULT_CFG)
            for c in cand_list:
                lat = _bench_kernel(q_in, w_fp8, x_s, w_scale, C, M_i, N_i, K_i, c, warmup=6, iters=25)
                if lat is not None and (best_lat is None or lat < best_lat):
                    best_lat = lat
                    best_cfg = c

            # Re-measure default and winner symmetrically with higher iters
            def_lat = _bench_kernel(q_in, w_fp8, x_s, w_scale, C, M_i, N_i, K_i, DEFAULT_CFG, warmup=10, iters=50)
            best_lat = _bench_kernel(q_in, w_fp8, x_s, w_scale, C, M_i, N_i, K_i, best_cfg, warmup=10, iters=50)
            if def_lat is not None and (best_lat is None or def_lat <= best_lat):
                best_lat = def_lat
                best_cfg = dict(DEFAULT_CFG)

            # Accuracy verify at M in (4, 16, 128)
            acc_ok = True
            cos_v, l2_v = None, None
            if M in (4, 16, 128):
                C.zero_()
                _run_triton_kernel(q_in, w_fp8, x_s, w_scale, C, M_i, N_i, K_i, best_cfg)
                torch.musa.synchronize()
                ref = torch.matmul(x.float(), w_dq_f32.t())
                cos_v, l2_v = _check_acc(C, ref)
                if cos_v < 0.9994 or l2_v > 0.035:
                    acc_ok = False
                    best_cfg = dict(DEFAULT_CFG)
                    best_lat = def_lat

            # End-to-end comparison with per_token_group_quant_fp8 vs mp31_fp8_blk128_gemv for M<=8
            e2e_tri = _bench_e2e(
                lambda: (
                    lambda qi, xs: _run_triton_kernel(qi, w_fp8, xs, w_scale, C, M_i, N_i, K_i, best_cfg)
                )(*fp8_utils.per_token_group_quant_fp8(x, 128, column_major_scales=False))
            )
            e2e_gemv = None
            if M <= 8 and fp8_lib is not None:
                out_g = torch.empty((M, N), dtype=torch.bfloat16, device=device)

                def _gemv_call():
                    rc = fp8_lib.mp31_fp8_blk128_gemv(
                        torch.musa.current_stream().musa_stream,
                        x.data_ptr(),
                        w_fp8.data_ptr(),
                        w_scale.data_ptr(),
                        0,
                        out_g.data_ptr(),
                        M,
                        N,
                        K,
                    )
                    if rc != 0:
                        raise RuntimeError(f"rc={rc}")
                    return out_g

                e2e_gemv = _bench_e2e(_gemv_call)

            gain_pct = ((def_lat - best_lat) / def_lat * 100.0) if (def_lat and best_lat) else 0.0
            tuned_map[str(M)] = best_cfg
            c_desc = f"BM={best_cfg['BLOCK_SIZE_M']},BN={best_cfg['BLOCK_SIZE_N']},GM={best_cfg['GROUP_SIZE_M']},W={best_cfg['num_warps']}"
            gemv_s = f"{e2e_gemv:12.1f}" if e2e_gemv is not None else "           -"
            print(
                f"{M:4d} | {def_lat:8.1f} | {best_lat:8.1f} | {gain_pct:6.1f}% | {e2e_tri:11.1f} | {gemv_s} | {c_desc}"
            )
            shape_rows.append(
                {
                    "M": M,
                    "default_us": round(def_lat, 2) if def_lat else None,
                    "best_us": round(best_lat, 2) if best_lat else None,
                    "gain_pct": round(gain_pct, 2),
                    "e2e_tuned_triton_us": round(e2e_tri, 2) if e2e_tri else None,
                    "e2e_gemv_us": round(e2e_gemv, 2) if e2e_gemv else None,
                    "best_cfg": best_cfg,
                    "cos_sim": round(cos_v, 6) if cos_v is not None else None,
                    "rel_l2": round(l2_v, 6) if l2_v is not None else None,
                    "acc_ok": acc_ok,
                }
            )

        cfg_filename = f"N={N},K={K},device_name={dev_name},dtype=fp8_w8a8,block_shape=[128, 128].json"
        cfg_path = os.path.join(CONFIG_DIR, cfg_filename)
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(tuned_map, f, indent=2)
        full_report["written_configs"].append(cfg_path)
        full_report["shapes"][sname] = {
            "N": N,
            "K": K,
            "config_path": cfg_path,
            "tune_time_s": round(time.perf_counter() - t_shape0, 1),
            "rows": shape_rows,
        }
        del w_true, w_blocks, amax, w_scale, w_fp8, w_dq_f32
        torch.musa.empty_cache()

    out_path = "/h/qwen38_27b_pr/results/p1a_fp8_triton_tuning.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)
    print(f"\nTuning completed! Report saved -> {out_path}")


if __name__ == "__main__":
    main()
