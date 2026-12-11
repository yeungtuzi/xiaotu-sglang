#!/usr/bin/env python3
"""Step 1.1: MTT S5000 BF16 lm_head (248K vs 64K vs 32K vs 16K) + topk/argmax microbenchmark."""

import json
import os
import time
from typing import Any, Callable, Dict, List

import torch
import torch.nn.functional as F
import torch_musa  # noqa: F401


SHAPES = [
    ("lm_head_248k_tp1", 248320, 5120),
    ("lm_head_124k_tp2", 124160, 5120),
    ("lm_head_64k_draft", 65536, 5120),
    ("lm_head_32k_draft", 32768, 5120),
    ("lm_head_16k_draft_tp2", 16384, 5120),
]
M_LIST = [1, 2, 3, 4, 8, 16, 32]


def _bench(fn: Callable[[], Any], warmup: int = 10, iters: int = 50) -> Dict[str, float]:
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
    return {
        "median_us": round(times_ms[len(times_ms) // 2] * 1000.0, 2),
        "mean_us": round((sum(times_ms) / len(times_ms)) * 1000.0, 2),
    }


def main() -> None:
    os.makedirs("/h/qwen38_27b_pr/results", exist_ok=True)
    device = torch.device("musa:0")
    torch.musa.set_device(0)
    torch.manual_seed(0)

    out: Dict[str, Any] = {
        "device": torch.musa.get_device_name(0),
        "shapes": {},
    }

    print(
        f"{'Shape':<22} | {'M':>3} | {'Linear(us)':>10} | {'BW(GB/s)':>8} | "
        f"{'Argmax(us)':>10} | {'TopK4(us)':>9} | {'Tot(Linear+Argmax,us)':>21}"
    )
    print("-" * 102)

    for name, N, K in SHAPES:
        w = (torch.randn((N, K), dtype=torch.bfloat16, device=device) * 0.02).contiguous()
        rows: List[Dict[str, Any]] = []
        for M in M_LIST:
            x = (torch.randn((M, K), dtype=torch.bfloat16, device=device) * 0.5).contiguous()
            logits = F.linear(x, w)

            t_lin = _bench(lambda: F.linear(x, w))
            t_arg = _bench(lambda: torch.argmax(logits, dim=-1))
            t_tk4 = _bench(lambda: torch.topk(logits, 4, dim=-1))

            sec = t_lin["median_us"] * 1e-6
            total_bytes = M * K * 2 + N * K * 2 + M * N * 2
            gbps = round(total_bytes / sec / 1e9, 1)
            tot_us = round(t_lin["median_us"] + t_arg["median_us"], 2)

            print(
                f"{name:<22} | {M:3d} | {t_lin['median_us']:10.1f} | {gbps:8.1f} | "
                f"{t_arg['median_us']:10.1f} | {t_tk4['median_us']:9.1f} | {tot_us:21.1f}"
            )
            rows.append(
                {
                    "M": M,
                    "linear_us": t_lin["median_us"],
                    "bw_gbps": gbps,
                    "argmax_us": t_arg["median_us"],
                    "topk4_us": t_tk4["median_us"],
                    "total_linear_argmax_us": tot_us,
                }
            )
        out["shapes"][name] = {"N": N, "K": K, "rows": rows}
        del w
        torch.musa.empty_cache()

    out_path = "/h/qwen38_27b_pr/results/p1a_lm_head_microbench.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
