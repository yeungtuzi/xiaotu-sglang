#!/usr/bin/env python3
"""moe_layout.py —— 判定 dump 出来的 w1/w2 与检查点专家张量的对应关系。

检查点在容器内：/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4
用法：python3 moe_layout.py /path/moe_L0_M51.pt
"""
import json
import struct
import sys

import torch

M = "/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"
LAYER = 0


def read_tensors(path, names):
    """只读指定张量（避免整 shard 载入）。"""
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
            dt = {
                "U8": torch.uint8,
                "F32": torch.float32,
                "BF16": torch.bfloat16,
                "F8_E4M3": torch.float8_e4m3fn,
                "I64": torch.int64,
            }[info["dtype"]]
            out[nm] = torch.frombuffer(bytearray(buf), dtype=dt).reshape(info["shape"])
    return out


def main():
    p = sys.argv[1]
    d = torch.load(p, map_location="cpu")
    w1, w2 = d["w1"], d["w2"]
    print("dump:", p)
    print("  hidden", tuple(d["hidden"].shape), "out", tuple(d["out"].shape))
    print("  w1", tuple(w1.shape), w1.dtype, "w2", tuple(w2.shape), w2.dtype)
    print("  block_shape", d["block_shape"], "rsf", d["routed_scaling_factor"],
          "interleaved", d["gate_up_interleaved"])
    idx = json.load(open(M + "/model.safetensors.index.json"))["weight_map"]
    pre = "model.language_model.layers.%d.mlp.experts" % LAYER
    want = []
    for e in (0, 1):
        for nm in ("gate_proj", "up_proj", "down_proj"):
            for suf in ("weight", "weight_scale"):
                k = "%s.%d.%s.%s" % (pre, e, nm, suf)
                if k in idx:
                    want.append(k)
    shards = sorted({idx[k] for k in want})
    ck = {}
    for s in shards:
        ck.update(read_tensors(M + "/" + s, [k for k in want if idx[k] == s]))
    for e in (0, 1):
        g = ck["%s.%d.gate_proj.weight" % (pre, e)]
        u = ck["%s.%d.up_proj.weight" % (pre, e)]
        dn = ck["%s.%d.down_proj.weight" % (pre, e)]
        print("ckpt e%d: gate%s up%s down%s" % (e, tuple(g.shape), tuple(u.shape), tuple(dn.shape)))
        W = w1[e]
        print("   w1[e] == gate ?", torch.equal(W, g), " == up ?", torch.equal(W, u))
        # 也许 w1 是 gate/up 在 N 上交错的视图（1280 = 2*640 但这里只有 640 行）
        cand = {
            "cat(gate,up,0)[0:640]": torch.cat([g, u], 0)[: W.shape[0]],
            "interleave(gate,up)": torch.stack([g, u], 1).reshape(2 * g.shape[0], -1)[: W.shape[0]],
        }
        for nm, c in cand.items():
            print("   w1[e] == %s ?" % nm, torch.equal(W, c[: W.shape[0], : W.shape[1]]))
        print("   w2[e] == down ?", torch.equal(w2[e], dn))
    # 检查 w1 行数是否 = 2*640 但被 reshape 过
    print("w1 numel/expert", w1[0].numel(), " two proj numel", 2 * ck["%s.0.gate_proj.weight" % pre].numel())
    return 0


if __name__ == "__main__":
    sys.exit(main())
