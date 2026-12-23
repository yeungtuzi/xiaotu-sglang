"""ds41f CPU MoE 可行性标定：

1) 从 safetensors 里取某一层的 384 个专家（fp4 打包 I8 + ue8m0 group-32 scale）；
2) 实测：加载耗时/字节、单专家反量化耗时、单专家 matvec 耗时（多线程）；
3) 外推"纯 CPU 解码"的单 token MoE 成本 ⇒ 预测 tok/s。

fp4 码表：E2M1（0, .5, 1, 1.5, 2, 3, 4, 6，带符号），scale 为 ue8m0（2^(e-127)），每 32 个元素一组。
"""
import argparse, json, os, time
import numpy as np
import torch
from safetensors import safe_open

D = "/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017"

# E2M1 正半轴码表 + 符号位
_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


def fp4_to_bf16(weight_i8: torch.Tensor, scale_e8m0: torch.Tensor, group: int = 32) -> torch.Tensor:
    """[rows, cols/2] int8 + [rows, cols/group] e8m0 → [rows, cols] bf16."""
    rows, half = weight_i8.shape
    b = weight_i8.view(torch.uint8)
    lo = (b & 0x0F).to(torch.long)
    hi = (b >> 4).to(torch.long)
    lut = torch.cat([_E2M1, -_E2M1])  # 8 个码值 + 符号
    lo_v = lut[lo]
    hi_v = lut[hi]
    vals = torch.empty(rows, half * 2, dtype=torch.float32)
    vals[:, 0::2] = lo_v
    vals[:, 1::2] = hi_v
    # ue8m0: 2^(e-127)
    sc = torch.pow(2.0, scale_e8m0.view(torch.uint8).to(torch.float32) - 127.0)
    vals = vals.view(rows, -1, group) * sc.unsqueeze(-1)
    return vals.view(rows, half * 2).to(torch.bfloat16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=6)
    ap.add_argument("--experts", type=int, default=8, help="实测几个专家（其余按 384 外推）")
    ap.add_argument("--threads", type=int, default=32)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    idx = json.load(open(f"{D}/model.safetensors.index.json"))["weight_map"]

    def find(name):
        return idx.get(name)

    names = []
    for e in range(args.experts):
        for w in ("w1", "w2", "w3"):
            n = f"layers.{args.layer}.ffn.experts.{e}.{w}.weight"
            names.append((e, w, n, idx[n]))
    shards = sorted({f for *_, f in names})
    print(f"层 {args.layer}：{args.experts} 个专家，涉及 {len(shards)} 个 shard")

    t0 = time.time()
    data = {}
    for shard in shards:
        with safe_open(os.path.join(D, shard), framework="pt") as f:
            for e, w, n, fname in names:
                if fname != shard:
                    continue
                data[(e, w)] = (f.get_tensor(n), f.get_tensor(n.replace(".weight", ".scale")))
    load_s = time.time() - t0
    nbytes = sum(t.numel() * t.element_size() + s.numel() * s.element_size() for t, s in data.values())
    print(f"加载 {len(data)} 个张量：{nbytes/2**30:.2f} GiB，{load_s:.2f}s "
          f"⇒ {nbytes/2**30/max(load_s,1e-9):.2f} GiB/s")

    # 反量化 + matvec 计时
    torch.manual_seed(0)
    t_deq = t_mv = 0.0
    for (e, w), (wt, sc) in list(data.items())[:6]:
        t = time.time()
        bf = fp4_to_bf16(wt, sc)
        t_deq += time.time() - t

    W1 = fp4_to_bf16(*data[(0, "w1")])   # [2304, 5120]
    W3 = fp4_to_bf16(*data[(0, "w3")])
    W2 = fp4_to_bf16(*data[(0, "w2")])   # [5120, 2304]
    x = torch.randn(1, W1.shape[1], dtype=torch.bfloat16)
    for _ in range(3):  # warmup
        h = (W1 @ x.T) * (W3 @ x.T)
        _ = W2 @ h
    t = time.time()
    REP = 10
    for _ in range(REP):
        h = (W1 @ x.T) * (W3 @ x.T)
        y = W2 @ h
    mv = (time.time() - t) / REP
    print(f"单专家：反量化 {t_deq/6*1000:.1f} ms，matvec {mv*1000:.2f} ms（{args.threads} 线程）")

    per_token = 40 * 6 * mv
    print(f"外推：每 token 40 层 × 6 专家 × {mv*1000:.2f} ms = {per_token*1000:.0f} ms "
          f"⇒ 纯 CPU 解码上限 ≈ {1/per_token:.2f} tok/s")
    print(f"（若专家已缓存 bf16，则只剩 matvec；反量化 {t_deq/6*1000:.1f} ms/专家 只在首次）")


if __name__ == "__main__":
    main()
