#!/usr/bin/env python3
"""moe_layout2.py —— 用字节匹配确定 w1/w2 的分片与交错方式（TP=2）。"""
import json
import struct
import sys

import torch

M = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
pre = "model.language_model.layers.0.mlp.experts"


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


def main():
    d = torch.load(sys.argv[1], map_location="cpu")
    w1, w2 = d["w1"], d["w2"]
    idx = json.load(open(M + "/model.safetensors.index.json"))["weight_map"]
    want = []
    for nm in ("gate_proj", "up_proj", "down_proj"):
        for suf in ("weight", "weight_scale"):
            k = "%s.0.%s.%s" % (pre, nm, suf)
            want.append(k)
    shards = sorted({idx[k] for k in want})
    ck = {}
    for s in shards:
        ck.update(read_tensors(M + "/" + s, [k for k in want if idx[k] == s]))
    g = ck[pre + ".0.gate_proj.weight"]
    u = ck[pre + ".0.up_proj.weight"]
    dn = ck[pre + ".0.down_proj.weight"]
    W1, W2 = w1[0], w2[0]
    print("w1[0]", tuple(W1.shape), "w2[0]", tuple(W2.shape))
    print("gate", tuple(g.shape), "up", tuple(u.shape), "down", tuple(dn.shape))
    I = g.shape[0]
    hyps = {
        "cat(g,u)[0:640]": torch.cat([g, u], 0),
        "stack(g,u,1).reshape(-1,K)": torch.stack([g, u], 1).reshape(2 * I, -1),
    }
    for nm, full in hyps.items():
        for r in range(2):
            lo = r * (full.shape[0] // 2)
            hi = lo + full.shape[0] // 2
            print("  %-32s rank%d slice == w1[0] ? %s" % (nm, r, torch.equal(full[lo:hi], W1)))
    for r in range(2):
        lo = r * (dn.shape[1] // 2)
        print("  down cols[%d:%d] == w2[0] ?" % (lo, lo + dn.shape[1] // 2),
              torch.equal(dn[:, lo: lo + dn.shape[1] // 2], W2))
    # 逐行找 w1 的每行在 gate/up 中的位置（前 8 行）
    print("行匹配（前 8 行）:")
    for i in range(8):
        row = W1[i]
        ig = (g == row).all(1).nonzero().flatten().tolist()
        iu = (u == row).all(1).nonzero().flatten().tolist()
        print("   w1 row %d -> gate%s up%s" % (i, ig[:3], iu[:3]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
