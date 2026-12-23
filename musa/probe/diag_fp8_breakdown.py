#!/usr/bin/env python3
"""Break down fp8_e2e time into quantize_act_colmajor vs MUTLASS GEMM, and check GK=512 vs GK=256."""
import sys
import time
import torch
sys.path.insert(0, "/h/sglang-qsa/python")
from sglang.srt.layers.moe.fp8_prefill_gemm import (
    load_lib,
    mp31_fp8_linear,
    quantize_act_colmajor,
    _get_workspace,
)

def wall_best(fn, iters=10):
    for _ in range(3):
        fn()
    torch.musa.synchronize()
    best = 1e9
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.musa.synchronize()
        best = min(best, time.perf_counter() - t0)
    return best

def main():
    lib = load_lib()
    torch.musa.set_device(0)
    dev = torch.device("musa", 0)
    print("device props:", torch.musa.get_device_properties(0), flush=True)

    shapes = [
        ("wq_a", 1280, 5120, 0, 256, 512),
        ("wq_b", 32768, 1280, 4, 256, 1280),
        ("wo_a", 8192, 4096, 0, 256, 512),
        ("wo_b", 5120, 8192, 0, 256, 512),
        ("wkv", 512, 5120, 1, 128, 512),
        ("sh_w1_256", 2304, 5120, 2, 256, 256),
        ("sh_w1_512", 2304, 5120, 0, 256, 512),
        ("sh_w2_768", 5120, 2304, 3, 256, 768),
        ("sh_w2_256", 5120, 2304, 2, 256, 256),
    ]
    for M in (2048, 8192):
        print(f"=== M={M} BREAKDOWN ===", flush=True)
        for tag, N, K, mode, bm, gk in shapes:
            x = torch.randn(M, K, dtype=torch.bfloat16, device=dev)
            w = torch.randn(N, K, dtype=torch.float32, device=dev).to(torch.float8_e4m3fn)
            sb = torch.ones((K // gk, ((N + 255) // 256) * 2), dtype=torch.float32, device=dev)
            out = torch.empty((M, N), dtype=torch.bfloat16, device=dev)

            t_q = wall_best(lambda: quantize_act_colmajor(x, bm, gk))
            qa, sa = quantize_act_colmajor(x, bm, gk)
            ws_bytes = int(lib.mp31_fp8_block_gemm_ws_size(M, N, K, mode))
            ws_buf = _get_workspace(ws_bytes, dev)
            ws_ptr = int(ws_buf.data_ptr()) if ws_buf is not None else 0
            stream_ptr = int(torch.musa.current_stream(dev).musa_stream)

            def run_gemm():
                rc = lib.mp31_fp8_block_gemm_bf16(
                    int(qa.data_ptr()), int(w.data_ptr()), int(sa.data_ptr()), int(sb.data_ptr()),
                    int(out.data_ptr()), ws_ptr, ws_bytes, M, N, K, mode, stream_ptr
                )
                assert rc == 0

            t_g = wall_best(run_gemm)
            t_e2e = wall_best(lambda: mp31_fp8_linear(x, w, sb, mode, bm, gk, out=out))
            print(
                f"  {tag:<10} [{N:>5}x{K:<4}] mode={mode} gk={gk:<4} | "
                f"quant={t_q*1e6:6.1f}us gemm={t_g*1e6:6.1f}us ({2*M*N*K/t_g/1e12:5.1f}T) "
                f"e2e={t_e2e*1e6:6.1f}us ({2*M*N*K/t_e2e/1e12:5.1f}T)",
                flush=True,
            )

if __name__ == "__main__":
    main()
