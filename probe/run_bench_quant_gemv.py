#!/usr/bin/env python3
import ctypes
import time
import json
import torch
import torch.nn.functional as F
from safetensors import safe_open
import sys
sys.path.insert(0, "/h/sglang-qsa/python")
from sglang.srt.layers.moe.fp8_prefill_gemm import _scale_to_f32, quantize_act_colmajor, load_lib, _get_workspace

lib = ctypes.CDLL("/h/probe/_bench_quant_gemv.so")
lib.mp31_quant_act_colmajor_bf16.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p
]
lib.mp31_quant_act_rowwise_bf16.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p
]
lib.mp31_fp8_blk32_smallm_bf16.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.c_int, ctypes.c_void_p
]

def wall_best(fn, iters=12):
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

torch.musa.set_device(0)
dev = torch.device("musa", 0)
stream = int(torch.musa.current_stream(dev).musa_stream)

print("=== 1. NATIVE QUANT BENCHMARK & PARITY ===")
for M in (2048, 8192):
    for K, GK in [(5120, 512), (4096, 512), (8192, 512), (2304, 768), (1280, 1280)]:
        x = torch.randn(M, K, dtype=torch.bfloat16, device=dev)
        m_pad = ((M + 255) // 256) * 256
        q_tri, s_tri = quantize_act_colmajor(x, 256, GK)
        q_nat = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=dev)
        s_nat = torch.empty((K // GK, m_pad), dtype=torch.float32, device=dev)
        t_tri = wall_best(lambda: quantize_act_colmajor(x, 256, GK))
        t_nat = wall_best(lambda: lib.mp31_quant_act_colmajor_bf16(
            x.data_ptr(), q_nat.data_ptr(), s_nat.data_ptr(), x.stride(0), M, K, m_pad, GK, stream
        ))
        # Check parity
        lib.mp31_quant_act_colmajor_bf16(x.data_ptr(), q_nat.data_ptr(), s_nat.data_ptr(), x.stride(0), M, K, m_pad, GK, stream)
        torch.musa.synchronize()
        cos_q = F.cosine_similarity(q_nat.float().flatten(), q_tri.float().flatten(), dim=0).item()
        max_sd = (s_nat[:, :M] - s_tri[:, :M]).abs().max().item()
        # Rowwise check when K==1280
        extra = ""
        if K == 1280:
            qr = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=dev)
            sr = torch.empty((M, 1), dtype=torch.float32, device=dev)
            t_rw = wall_best(lambda: lib.mp31_quant_act_rowwise_bf16(x.data_ptr(), qr.data_ptr(), sr.data_ptr(), x.stride(0), M, K, stream))
            extra = f" | rowwise={t_rw*1e6:5.1f}us"
        print(f"  M={M:<4} K={K:<4} GK={GK:<4}: triton={t_tri*1e6:6.1f}us vs native={t_nat*1e6:5.1f}us ({t_tri/t_nat:.2f}x) cos_q={cos_q:.6f} max_sd={max_sd:.1e}{extra}", flush=True)

print("\n=== 2. NATIVE DECODE M=1, 4, 6 FP8 BLK32 GEMV vs BF16 CACHED (REAL WEIGHTS) ===")
base = "/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017"
wm = json.load(open(f"{base}/model.safetensors.index.json"))["weight_map"]
projs = [
    ("wq_a", "layers.6.attn.wq_a"),
    ("wq_b", "layers.6.attn.wq_b"),
    ("wo_a", "layers.6.attn.wo_a"),
    ("wo_b", "layers.6.attn.wo_b"),
    ("wkv", "layers.6.attn.wkv"),
    ("sh_w1", "layers.6.ffn.shared_experts.w1"),
    ("sh_w2", "layers.6.ffn.shared_experts.w2"),
    ("sh_w3", "layers.6.ffn.shared_experts.w3"),
]
layers = []
for tag, pfx in projs:
    wf = safe_open(f"{base}/{wm[pfx + '.weight']}", framework="pt", device="cpu")
    sf = safe_open(f"{base}/{wm[pfx + '.scale']}", framework="pt", device="cpu")
    w8 = wf.get_tensor(pfx + ".weight").to(dev)
    ws = _scale_to_f32(sf.get_tensor(pfx + ".scale").to(dev)).contiguous()
    n, k = w8.shape
    wb = (w8.float().view(n // 32, 32, k // 32, 32) * ws[:, None, :, None]).view(n, k).to(torch.bfloat16)
    layers.append((tag, w8, ws, wb))

for M in (1, 4, 6):
    sums = {0: 0.0, 1: 0.0, 2: 0.0, "bf": 0.0}
    print(f"--- M={M} ---", flush=True)
    for tag, w8, ws, wb in layers:
        n, k = w8.shape
        x1 = torch.randn(M, k, dtype=torch.bfloat16, device=dev)
        x2 = torch.randn(M, k, dtype=torch.bfloat16, device=dev)
        y1 = torch.empty((M, n), dtype=torch.bfloat16, device=dev)
        y2 = torch.empty((M, n), dtype=torch.bfloat16, device=dev)
        ref = F.linear(x1, wb)

        tb = wall_best(lambda: F.linear(x1, wb))
        sums["bf"] += tb
        row_s = f"  {tag:<6} [{n:>5}x{k:<4}] bf16={tb*1e6:5.1f}us"
        for var in (0, 1, 2):
            lib.mp31_fp8_blk32_smallm_bf16(x1.data_ptr(), w8.data_ptr(), ws.data_ptr(), y1.data_ptr(), M, n, k, x1.stride(0), w8.stride(0), ws.stride(0), y1.stride(0), var, stream)
            lib.mp31_fp8_blk32_smallm_bf16(x2.data_ptr(), w8.data_ptr(), ws.data_ptr(), y2.data_ptr(), M, n, k, x2.stride(0), w8.stride(0), ws.stride(0), y2.stride(0), var, stream)
            torch.musa.synchronize()
            assert (y1 - y2).abs().max().item() > 1e-2, f"write-verify fail {tag} M={M} var={var}"
            cos = F.cosine_similarity(y1.float().flatten(), ref.float().flatten(), dim=0).item()
            rel = (y1.float() - ref.float()).norm().item() / ref.float().norm().item()
            assert cos > 0.9999 and rel < 1e-2, f"parity fail {tag} M={M} var={var}: cos={cos} rel={rel}"
            tv = wall_best(lambda: lib.mp31_fp8_blk32_smallm_bf16(
                x1.data_ptr(), w8.data_ptr(), ws.data_ptr(), y1.data_ptr(), M, n, k, x1.stride(0), w8.stride(0), ws.stride(0), y1.stride(0), var, stream
            ))
            sums[var] += tv
            row_s += f" | v{var}={tv*1e6:5.1f}us"
        print(row_s, flush=True)
    print(f"  [M={M} SUM 8 projs] bf16={sums['bf']*1e6:.0f}us ({sums['bf']*40*1e3:.2f}ms/40L) | v0={sums[0]*1e6:.0f}us ({sums[0]*40*1e3:.2f}ms) | v1={sums[1]*1e6:.0f}us ({sums[1]*40*1e3:.2f}ms) | v2={sums[2]*1e6:.0f}us ({sums[2]*40*1e3:.2f}ms)", flush=True)
