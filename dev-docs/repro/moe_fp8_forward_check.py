#!/usr/bin/env python3
"""直接调用模型内的 qfnmx_moe_fp8_forward（合成权重，形状/打包与真实 checkpoint 一致）。

这是"模型内 illegal memory access"的最快复现器：不走服务、不用部署，
直接在容器里跑集成代码的完整链路（解包 → gate/up → SwiGLU → down → 加权归约）。

用法：
  MUSA_VISIBLE_DEVICES=1 python3 moe_fp8_forward_check.py --dev 0 [--tokens 32]
"""
import argparse
import sys
import time

import torch

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--E", type=int, default=512)
    ap.add_argument("--K", type=int, default=2560)
    ap.add_argument("--I", type=int, default=320)
    ap.add_argument("--dev", type=int, default=0)
    a = ap.parse_args()
    torch.musa.set_device(a.dev)

    from sglang.kernels.ops.moe.qfnmx_moe_fp8 import qfnmx_moe_fp8_forward

    T_, topk, E, K, I = a.tokens, a.topk, a.E, a.K, a.I
    N13 = 2 * I
    torch.manual_seed(0)
    hidden = (torch.randn(T_, K, device="musa") * 0.05).to(torch.bfloat16)
    w13 = torch.randint(0, 256, (E, N13, K // 2), dtype=torch.uint8, device="musa")
    s13 = torch.randint(124, 128, (E, N13, K // 32), dtype=torch.uint8, device="musa")
    w2 = torch.randint(0, 256, (E, K, I // 2), dtype=torch.uint8, device="musa")
    s2 = torch.randint(124, 128, (E, K, I // 32), dtype=torch.uint8, device="musa")
    topk_ids = torch.randint(0, E, (T_, topk), dtype=torch.int32, device="musa")
    topk_w = torch.rand((T_, topk), device="musa", dtype=torch.float32)
    topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)

    # 参考：dequant 权重后按 expert 计算（只取前 8 个 token，省时间）
    lut = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6],
        dtype=torch.float32, device="musa",
    )

    def deq(wp, ws):
        lo = (wp & 0xF).long()
        hi = (wp >> 4).long()
        n, kh = wp.shape
        out = torch.empty((n, kh * 2), dtype=torch.float32, device="musa")
        out[:, 0::2] = lut[lo]
        out[:, 1::2] = lut[hi]
        sc = (ws.to(torch.int32) << 23).view(torch.float32).repeat_interleave(32, dim=-1)
        return out * sc[:, : out.shape[1]]

    out = qfnmx_moe_fp8_forward(hidden, w13, s13, w2, s2, topk_w, topk_ids, activation="silu")
    torch.musa.synchronize()
    print("forward ok, out", tuple(out.shape), out.dtype,
          "absmax", out.float().abs().max().item())

    # 数值校验（前 2 个 token）：HIDDEN_Q=1 时参考也用 per-token fp8 量化过的激活，
    # 用来区分"GEMM 误差"与"激活量化误差"。
    import os as _os_q

    if _os_q.environ.get("HIDDEN_Q", "0") == "1":
        amax = hidden.float().abs().amax(dim=-1).clamp_min(1e-8)
        sc = (amax / 448.0).to(torch.float32)
        hidden = ((hidden.float() / sc[:, None]).to(torch.float8_e4m3fn).float() * sc[:, None]).to(torch.bfloat16)
        print("[HIDDEN_Q] 参考改用 fp8 量化后的激活")
    ref = torch.zeros_like(hidden, dtype=torch.float32)
    for t in range(2):
        acc = torch.zeros(K, dtype=torch.float32, device="musa")
        for j in range(topk):
            e = int(topk_ids[t, j])
            w13e = deq(w13[e], s13[e])          # [N13, K]
            w2e = deq(w2[e], s2[e])             # [K, I]
            g = hidden[t].float() @ w13e[:I].T  # [I]
            u = hidden[t].float() @ w13e[I:].T
            act = torch.nn.functional.silu(g) * u
            acc += (act @ w2e.T) * float(topk_w[t, j])
        ref[t] = acc
    err = (out[:2].float() - ref[:2]).abs().max().item()
    rel = err / ref[:2].abs().max().item()
    print(f"check vs dequant-ref: max_err={err:.3e} rel={rel:.3e}")


if __name__ == "__main__":
    main()
