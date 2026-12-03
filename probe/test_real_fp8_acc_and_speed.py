#!/usr/bin/env python3
"""Accuracy + latency comparison of FP8 scaling granularities on real ds41f weights."""
import json
import time
import torch
import torch.nn.functional as F
from safetensors import safe_open


def load_proj(base, wm, dev, prefix):
    w_file = wm[prefix + ".weight"]
    s_file = wm[prefix + ".scale"]
    wf = safe_open(f"{base}/{w_file}", framework="pt", device="cpu")
    sf = safe_open(f"{base}/{s_file}", framework="pt", device="cpu")
    return wf.get_tensor(prefix + ".weight").to(dev), sf.get_tensor(prefix + ".scale").to(dev)


def dequant_blk32(w, s):
    n, k = w.shape
    s_f32 = (s.view(torch.uint8).to(torch.int32) << 23).view(torch.float32)
    return (
        w.to(torch.float32).view(n // 32, 32, k // 32, 32)
        * s_f32[:, None, :, None]
    ).view(n, k).to(torch.bfloat16)


def q_grp2d_f8(t, gn, gk):
    n, k = t.shape
    bn = n // gn
    bk = k // gk
    v = t.float().view(bn, gn, bk, gk)
    s = v.abs().amax(dim=(1, 3)).clamp(min=1e-12) / 448.0  # [bn, bk]
    q = (v / s[:, None, :, None]).to(torch.float8_e4m3fn).view(n, k)
    return q, s


def dequant_grp2d(q, s, gn, gk):
    n, k = q.shape
    bn, bk = s.shape
    return (q.float().view(bn, gn, bk, gk) * s[:, None, :, None]).view(n, k)


def wall(fn, iters=10):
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
    torch.musa.set_device(0)
    dev = torch.device("musa", 0)
    base = "/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017"
    wm = json.load(open(f"{base}/model.safetensors.index.json"))["weight_map"]

    projs = [
        "layers.6.attn.wq_a",
        "layers.6.attn.wq_b",
        "layers.6.attn.wo_a",
        "layers.6.attn.wo_b",
        "layers.6.attn.wkv",
        "layers.6.ffn.shared_experts.w1",
        "layers.6.ffn.shared_experts.w2",
        "layers.6.ffn.shared_experts.w3",
    ]
    M = 2048
    g = torch.Generator(device="cpu").manual_seed(42)
    print(f"=== REAL WEIGHTS ACCURACY SIM (Exact [32,32] vs Requant [128,64]/[128,128]/[32,64]/k512/row) + BF16/{'_scaled_mm'} (M={M}) ===")
    for p in projs:
        w8, ws = load_proj(base, wm, dev, p)
        n, k = w8.shape
        wb = dequant_blk32(w8, ws)
        ch_sc = (1.0 + 4.0 * (torch.rand(1, k, generator=g) > 0.95).float()).bfloat16().to(dev)
        x = torch.randn(M, k, generator=g, dtype=torch.bfloat16).to(dev) * ch_sc
        ref = F.linear(x, wb).float()
        t_bf = wall(lambda: F.linear(x, wb))

        # Test accuracy across candidate block granularities (act=1xGK, w=GNxGK)
        res = []
        for label, gn, gk in [
            ("1x128x64", min(128, n), 64),
            ("1x128x128", min(128, n), 128),
            ("1x128x512", min(128, n), 512 if k % 512 == 0 else min(k, 256)),
            ("row", 1, k),
        ]:
            wq, wsc = q_grp2d_f8(wb, gn, gk)
            xq, xsc = q_grp2d_f8(x, 1, gk)
            wd = dequant_grp2d(wq, wsc, gn, gk)
            xd = dequant_grp2d(xq, xsc, 1, gk)
            out = xd @ wd.t()
            rmse = (out - ref).norm().item() / max(ref.norm().item(), 1e-8)
            cos = F.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item()
            res.append(f"{label}:rmse={rmse:.4f}/cos={cos:.5f}")

        # Rowwise _scaled_mm speed & exact fixed chunk k512/k1024 speed check
        wq_r, ws_r = q_grp2d_f8(wb, 1, k)
        xq_r, xs_r = q_grp2d_f8(x, 1, k)
        wt_r = wq_r.t().contiguous()
        xs_c = xs_r.contiguous()
        ws_c = ws_r.t().contiguous()
        t_row = wall(lambda: torch._scaled_mm(xq_r, wt_r, scale_a=xs_c, scale_b=ws_c, out_dtype=torch.bfloat16))
        out_r = torch._scaled_mm(xq_r, wt_r, scale_a=xs_c, scale_b=ws_c, out_dtype=torch.bfloat16).float()
        rmse_smm = (out_r - ref).norm().item() / max(ref.norm().item(), 1e-8)

        gk_c = 512 if k % 512 == 0 else 256
        nb = k // gk_c
        w_qc, w_sc = q_grp2d_f8(wb, 1, gk_c)
        x_qc, x_sc = q_grp2d_f8(x, 1, gk_c)
        wc_l = [w_qc[:, b*gk_c:(b+1)*gk_c].t().contiguous() for b in range(nb)]
        xc_l = [x_qc[:, b*gk_c:(b+1)*gk_c].contiguous() for b in range(nb)]
        xs_l = [x_sc[:, b:b+1].contiguous() for b in range(nb)]
        ws_l = [w_sc[:, b:b+1].t().contiguous() for b in range(nb)]
        out_c = torch.zeros_like(ref)
        for b in range(nb):
            out_c += torch._scaled_mm(xc_l[b], wc_l[b], scale_a=xs_l[b], scale_b=ws_l[b], out_dtype=torch.bfloat16).float()
        rmse_c = (out_c - ref).norm().item() / max(ref.norm().item(), 1e-8)

        bf_tf = 2 * M * n * k / t_bf / 1e12
        row_tf = 2 * M * n * k / t_row / 1e12
        print(
            f"{p:<32} [{n}x{k}] bf16={t_bf*1e6:.0f}us({bf_tf:.0f}T) "
            f"smm_row={t_row*1e6:.0f}us({row_tf:.0f}T,rmse={rmse_smm:.4f}) "
            f"smm_k{gk_c}_rmse={rmse_c:.4f} | " + " | ".join(res),
            flush=True,
        )


if __name__ == "__main__":
    main()
