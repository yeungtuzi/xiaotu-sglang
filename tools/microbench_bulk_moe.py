#!/usr/bin/env python3
"""microbench_bulk_moe.py —— 量化 ds41f GPU prefill 里"逐专家路径"的开销构成。

目的：回答"19.85 s 的 2048-token prefill 里，MoE 的 copy / dequant / GEMM 各占多少"，
从而决定该先改哪一段（而不是凭直觉）。

做法：直接调用**线上同一个函数** `gpu_moe_forward_bulk`（不复制实现），
再用 `_BULK_TIMING['copy']` 拆出 H2D 部分，单独循环测 dequant，剩下的归为 GEMM/归约。

用法（容器内，GPU 空闲时）：
  python3.10 microbench_bulk_moe.py [--T 2048] [--E 384] [--iters 2]
"""
import argparse
import os
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, "/h/sglang-qsa/python")

import torch  # noqa: E402

import sglang.srt.layers.moe.qfnmx_cpu_moe as M  # noqa: E402

H = 5120
I = 2304
GROUP = 32
GPK = GROUP  # fp4 每字节 2 个值，scale 每 32 个值一个


def build_layer(E: int):
    """造一个与真模型同形状的"专家层"（fp4 打包 + ue8m0 组尺度），全在宿主内存。"""
    t0 = time.perf_counter()
    w13 = torch.zeros((E, 2 * I, H // 2), dtype=torch.int8)
    w2 = torch.zeros((E, H, I // 2), dtype=torch.int8)
    s13 = torch.zeros((E, 2 * I, H // GPK), dtype=torch.uint8)
    s2 = torch.zeros((E, H, I // GPK), dtype=torch.uint8)
    # 尺度给一个中性值（e8m0 的 127 = 2^0），避免全零导致反量化出次正规数影响计时
    s13.fill_(127)
    s2.fill_(127)
    layer = SimpleNamespace(
        w13_weight=w13, w2_weight=w2,
        w13_weight_scale_inv=s13, w2_weight_scale_inv=s2,
        layer_id=0,
    )
    gib = (w13.numel() + w2.numel() + s13.numel() + s2.numel()) / 2**30
    print(f"[build] E={E} 权重量 {gib:.2f} GiB（宿主）  {time.perf_counter()-t0:.1f}s", flush=True)
    return layer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=2048)
    ap.add_argument("--E", type=int, default=384)
    ap.add_argument("--iters", type=int, default=2)
    ap.add_argument("--device", default="musa")
    a = ap.parse_args()

    os.environ.setdefault("QFNMX_MOE_TIMING", "1")
    dev = torch.device(a.device)
    print("[dev]", torch.get_device_name(0) if hasattr(torch, "get_device_name") else a.device,
          flush=True)

    layer = build_layer(a.E)

    T, Kc = a.T, 6
    torch.manual_seed(0)
    x = torch.randn(T, H, dtype=torch.bfloat16, device=dev)
    topk_ids = torch.randint(0, a.E, (T, Kc), dtype=torch.int32, device=dev)
    topk_w = torch.full((T, Kc), 1.0 / Kc, dtype=torch.float32, device=dev)
    topk = SimpleNamespace(topk_ids=topk_ids, topk_weights=topk_w)

    uniq = int(torch.unique(topk_ids).numel())
    print(f"[input] T={T} topk={Kc} uniq_experts={uniq}/{a.E}", flush=True)

    # ---- 1) 线上函数整体 ----
    totals = []
    for i in range(a.iters):
        M._BULK_TIMING["copy"] = 0.0
        M._BULK_TIMING["dequant"] = 0.0
        t0 = time.perf_counter()
        out = M.gpu_moe_forward_bulk(layer, x, topk)
        dt = time.perf_counter() - t0
        torch.musa.synchronize()
        totals.append(dt)
        print(f"[total] iter{i}: {dt*1000:.1f} ms  (其中 copy={M._BULK_TIMING['copy']*1000:.1f} ms)",
              flush=True)
    tot = min(totals)
    copy_s = M._BULK_TIMING["copy"]

    # ---- 2) 只测反量化 ----
    t0 = time.perf_counter()
    n_deq = 0
    for e in range(a.E):
        w13 = M._materialize(layer.w13_weight[e].to(dev), layer.w13_weight_scale_inv[e].to(dev))
        w2 = M._materialize(layer.w2_weight[e].to(dev), layer.w2_weight_scale_inv[e].to(dev))
        n_deq += 1
        del w13, w2
    torch.musa.synchronize()
    dt_deq = time.perf_counter() - t0
    print(f"[dequant-only] {a.E} 专家: {dt_deq*1000:.1f} ms "
          f"({dt_deq/a.E*1000:.2f} ms/专家，含 H2D 小拷贝)", flush=True)

    # ---- 3) 只测反量化（权重已在 GPU 上，排除 H2D）----
    g_w13 = layer.w13_weight[:32].to(dev)
    g_w2 = layer.w2_weight[:32].to(dev)
    g_s13 = layer.w13_weight_scale_inv[:32].to(dev)
    g_s2 = layer.w2_weight_scale_inv[:32].to(dev)
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(3):
        for e in range(32):
            w13 = M._materialize(g_w13[e], g_s13[e])
            w2 = M._materialize(g_w2[e], g_s2[e])
    torch.musa.synchronize()
    dt_deq_gpu = (time.perf_counter() - t0) / 3
    print(f"[dequant-gpu] 32 专家: {dt_deq_gpu*1000:.1f} ms "
          f"({dt_deq_gpu/32*1000:.2f} ms/专家，纯 GPU)", flush=True)

    # ---- 4) 只测 GEMM（用已反量化的 32 个专家，模拟每专家 ~x 个 token）----
    t_per = max(1, T * Kc // a.E)
    xi = torch.randn(t_per, H, dtype=torch.bfloat16, device=dev)
    w13b = M._materialize(g_w13[0], g_s13[0])
    w2b = M._materialize(g_w2[0], g_s2[0])
    half = w13b.shape[0] // 2
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        for e in range(32):
            g = torch.nn.functional.linear(xi, w13b[:half])
            u = torch.nn.functional.linear(xi, w13b[half:])
            act = torch.nn.functional.silu(g) * u
            y = torch.nn.functional.linear(act, w2b)
    torch.musa.synchronize()
    dt_gemm = (time.perf_counter() - t0) / 10
    print(f"[gemm-only] 32 专家 × m={t_per}: {dt_gemm*1000:.1f} ms "
          f"({dt_gemm/32*1000:.2f} ms/专家)", flush=True)

    print("\n=== 折算到整层（%d 个唯一专家）===" % uniq, flush=True)
    per_e = tot / uniq
    print(f"实测整层 {tot*1000:.1f} ms  =>  {per_e*1000:.2f} ms/专家", flush=True)
    print(f"  copy   {copy_s*1000:7.1f} ms  {copy_s/tot*100:5.1f}%", flush=True)
    print(f"  dequant(估) {dt_deq_gpu/32*uniq*1000:7.1f} ms  {dt_deq_gpu/32*uniq/tot*100:5.1f}%"
          f"  (纯 GPU 反量化 {dt_deq_gpu/32*1000:.2f} ms/专家)", flush=True)
    rest = tot - copy_s - dt_deq_gpu / 32 * uniq
    print(f"  GEMM+归约(余) {rest*1000:7.1f} ms  {rest/tot*100:5.1f}%", flush=True)
    print(f"  gemm-only 单测 {dt_gemm/32*1000:.2f} ms/专家 ⇒ 整层 "
          f"{dt_gemm/32*uniq*1000:.1f} ms", flush=True)


if __name__ == "__main__":
    main()