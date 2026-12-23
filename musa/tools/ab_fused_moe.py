#!/usr/bin/env python3
"""ab_fused_moe.py —— 对比 `gpu_moe_forward_fused`（新，融合内核）与
`gpu_moe_forward_bulk`（旧，逐专家物化+3 GEMM）的**数值与耗时**。

用**真模型的形状与 dtype**：w13 [E, 4608, 2560] int8、w2 [E, 5120, 1152] int8、
scale 为 float8_e8m0 [rows, cols/32]（实测自 safetensors header）。

用法：
  python3.10 ab_fused_moe.py --E 8  --T 64      # 小形状，验数值
  python3.10 ab_fused_moe.py --E 384 --T 2048   # 真形状，看耗时
"""
import argparse
import os
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, "/h/sglang-qsa/python")

import torch  # noqa: E402

import sglang.srt.layers.moe.qfnmx_cpu_moe as M  # noqa: E402
from sglang.srt.layers.moe import qfnmx_fused_moe as FK  # noqa: E402

H, I, K = 5120, 2304, 6


def build_layer(E, dev):
    """真格式：I8 打包权重 + float8_e8m0 组尺度。"""
    w13 = torch.randint(-128, 128, (E, 2 * I, H // 2), dtype=torch.int8)
    w2 = torch.randint(-128, 128, (E, H, I // 2), dtype=torch.int8)
    # e8m0 用 120..132（≈2^-7..2^5），避免全 0 造成次正规数拖慢
    s13 = torch.randint(118, 134, (E, 2 * I, H // FK.GKS_I), dtype=torch.uint8).view(torch.float8_e8m0fnu)
    s2 = torch.randint(118, 134, (E, H, I // FK.GKS_I), dtype=torch.uint8).view(torch.float8_e8m0fnu)
    return SimpleNamespace(
        w13_weight=w13, w2_weight=w2,
        w13_weight_scale_inv=s13, w2_weight_scale_inv=s2,
        layer_id=0,
        _dev=dev,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--E", type=int, default=384)
    ap.add_argument("--T", type=int, default=2048)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--skip-bulk", action="store_true")
    a = ap.parse_args()

    os.environ["QFNMX_MOE_TIMING"] = "1"
    os.environ.setdefault("QFNMX_GPU_PREFILL_CHUNK", "32")
    dev = torch.device("musa")

    torch.manual_seed(0)
    layer = build_layer(a.E, dev)
    x = (torch.randn(a.T, H, device=dev) * 0.05).to(torch.bfloat16)
    ids = torch.randint(0, a.E, (a.T, K), dtype=torch.int32, device=dev)
    wts = torch.softmax(torch.randn(a.T, K, device=dev), dim=-1)
    topk = SimpleNamespace(topk_ids=ids, topk_weights=wts)

    print(f"[cfg] E={a.E} T={a.T} topk={K} chunk={os.environ['QFNMX_GPU_PREFILL_CHUNK']}",
          flush=True)

    # ---- 新路径 ----
    t0 = time.perf_counter()
    out_new = M.gpu_moe_forward_fused(layer, x, topk)
    torch.musa.synchronize()
    t_new1 = time.perf_counter() - t0
    for _ in range(a.iters):
        t0 = time.perf_counter()
        out_new = M.gpu_moe_forward_fused(layer, x, topk)
        torch.musa.synchronize()
        t_new = time.perf_counter() - t0
    print(f"[fused] 首跑 {t_new1*1000:.1f} ms，稳态 {t_new*1000:.1f} ms/层", flush=True)

    if a.skip_bulk:
        return
    # ---- 旧路径（同一份输入）----
    t0 = time.perf_counter()
    out_old = M.gpu_moe_forward_bulk(layer, x, topk)
    torch.musa.synchronize()
    t_old1 = time.perf_counter() - t0
    for _ in range(max(1, a.iters - 1)):
        t0 = time.perf_counter()
        out_old = M.gpu_moe_forward_bulk(layer, x, topk)
        torch.musa.synchronize()
        t_old = time.perf_counter() - t0
    print(f"[bulk ] 首跑 {t_old1*1000:.1f} ms，稳态 {t_old*1000:.1f} ms/层", flush=True)

    d = (out_new.float() - out_old.float()).abs()
    scale = out_old.float().abs().max().item()
    rel = d.max().item() / (scale + 1e-12)
    print(f"[数值] max|diff|={d.max().item():.4e}  rel={rel:.3e}  "
          f"{'PASS' if rel < 3e-2 else 'FAIL'}", flush=True)
    print(f"[加速] {t_old/t_new:.2f}×", flush=True)


if __name__ == "__main__":
    main()