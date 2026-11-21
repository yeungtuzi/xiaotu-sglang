#!/usr/bin/env python3
"""moe_ref.py —— 用"纯 torch 反量化参考"核对 MXFP4 MoE kernel 的数值。

已确认的布局（TP=2，rank1 的 dump）：
  w1[e] = cat([gate[e][r*I:(r+1)*I], up[e][r*I:(r+1)*I]], 0)  uint8（K 维 2 值/字节，低半字节=偶 K）
  w2[e] = down[e][:, r*I/2:(r+1)*I/2]                          uint8
  scale = E8M0（uint8）：值 × 2^(s-127)，每 32 个 K 一个 scale
计算：h = silu(gate@x) * (up@x)；y = down@h；out[t] = Σ_k wk * y_e
"""
import json
import struct
import sys

import torch

M = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
pre = "model.language_model.layers.0.mlp.experts"
LUT = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def read_tensors(path, names):
    out = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
        for nm in names:
            info = hdr[nm]
            beg, end = info["data_offsets"]
            f.seek(base + beg)
            buf = f.read(end - beg)
            dt = {"U8": torch.uint8, "F32": torch.float32, "BF16": torch.bfloat16,
                  "F8_E4M3": torch.float8_e4m3fn, "I64": torch.int64}[info["dtype"]]
            out[nm] = torch.frombuffer(bytearray(buf), dtype=dt).reshape(info["shape"])
    return out


def unpack(packed, scale_u8):
    """packed: (N, K//2) uint8; scale_u8: (N, K//32) uint8 -> (N,K) float32"""
    N, Kh = packed.shape
    K = Kh * 2
    b = packed.to(torch.int32)
    lo = b & 0x0F
    hi = (b >> 4) & 0x0F
    vals = torch.empty(N, K, dtype=torch.float32)
    vals[:, 0::2] = LUT[lo & 0x7] * torch.where((lo & 0x8) > 0, -1.0, 1.0)
    vals[:, 1::2] = LUT[hi & 0x7] * torch.where((hi & 0x8) > 0, -1.0, 1.0)
    s = torch.pow(2.0, scale_u8.to(torch.float32) - 127.0)  # (N, K//32)
    return (vals.view(N, K // 32, 32) * s.unsqueeze(-1)).view(N, K)


def main():
    d = torch.load(sys.argv[1], map_location="cpu")
    ntok = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    x = d["hidden"].to(torch.float32)
    ids = d["topk_ids"]
    wts = d["topk_weights"]
    ours = d["out"]
    rsf = d["routed_scaling_factor"]
    T = x.shape[0]
    ntok = min(ntok, T)
    print("tokens=%d topk=%d rsf=%s  w1=%s w2=%s" % (T, ids.shape[1], rsf,
          tuple(d["w1"].shape), tuple(d["w2"].shape)))
    idx = json.load(open(M + "/model.safetensors.index.json"))["weight_map"]
    used = sorted({int(e) for e in ids[:ntok].flatten().tolist()})
    want, shards = [], set()
    for e in used:
        for nm in ("gate_proj", "up_proj", "down_proj"):
            for suf in ("weight", "weight_scale"):
                k = "%s.%d.%s.%s" % (pre, e, nm, suf)
                if k in idx:
                    want.append(k)
                    shards.add(idx[k])
    ck = {}
    for s in sorted(shards):
        ck.update(read_tensors(M + "/" + s, [k for k in want if idx[k] == s]))
    # rank1：intermediate 通道 320..639
    ILOC = 320
    OFF = 320
    cache = {}

    def expert(e):
        if e in cache:
            return cache[e]
        g = unpack(ck["%s.%d.gate_proj.weight" % (pre, e)][OFF:OFF + ILOC],
                   ck["%s.%d.gate_proj.weight_scale" % (pre, e)][OFF:OFF + ILOC])
        u = unpack(ck["%s.%d.up_proj.weight" % (pre, e)][OFF:OFF + ILOC],
                   ck["%s.%d.up_proj.weight_scale" % (pre, e)][OFF:OFF + ILOC])
        dn = unpack(ck["%s.%d.down_proj.weight" % (pre, e)][:, OFF // 2:(OFF + ILOC) // 2],
                    ck["%s.%d.down_proj.weight_scale" % (pre, e)][:, OFF // 32:(OFF + ILOC) // 32])
        cache[e] = (g, u, dn)
        return cache[e]

    ref = torch.zeros(ntok, x.shape[1], dtype=torch.float32)
    for t in range(ntok):
        xt = x[t]
        acc = torch.zeros(x.shape[1], dtype=torch.float32)
        for k in range(ids.shape[1]):
            e = int(ids[t, k])
            g, u, dn = expert(e)
            h = torch.nn.functional.silu(g @ xt) * (u @ xt)
            acc += float(wts[t, k]) * (dn @ h)
        ref[t] = acc * rsf
    a = ours[:ntok].to(torch.float32)
    diff = (a - ref).abs()
    sc = float(a.abs().amax()) or 1.0
    print("max|ours-ref| = %.4e  (rel %.3e)   ours_absmax=%.3e ref_absmax=%.3e"
          % (float(diff.amax()), float(diff.amax()) / sc, float(a.abs().amax()),
             float(ref.abs().amax())))
    per_tok = diff.amax(dim=1)
    print("per-token maxdiff:", [round(float(v), 4) for v in per_tok[:12]])
    print("ref[0,:6]:", [round(float(v), 5) for v in ref[0, :6].tolist()])
    print("our[0,:6]:", [round(float(v), 5) for v in a[0, :6].tolist()])
    return 0


if __name__ == "__main__":
    sys.exit(main())
