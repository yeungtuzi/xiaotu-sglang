"""J388：验证"nope/rope 双 D 块"kernel 与旧 kernel 的数值一致性。

旧：BLOCK_D = next_pow2(576) = 1024（78% lane 空转，实测慢 3.02×）
新：D 拆成 512 + 64 两块（实测快 2.28×）

必须逐元素比对 max_score / denom / acc 三个输出。
"""
import sys

import torch

sys.path.insert(0, "/h/shim")
sys.path.insert(0, "/h/sglang-qsa/python")

from vllm.v1.attention.backends.mla.sparse_mla_kernels import (
    accumulate_indexed_sparse_mla_attention_chunk as ref,
)

TUNE = "/h/probe/mla_tune"


def set_dsplit(on: int):
    with open(TUNE, "w") as f:
        f.write(f"4 2 {on}\n")


def run(q, kv, idx, lens, scale):
    T, H, D = q.shape
    ms = torch.full((T, H), float("-inf"), dtype=torch.float32, device=q.device)
    dn = torch.zeros((T, H), dtype=torch.float32, device=q.device)
    ac = torch.zeros((T, H, D), dtype=torch.float32, device=q.device)
    ref(q, kv, idx, lens, scale, ms, dn, ac)
    torch.musa.synchronize()
    return ms, dn, ac


def main():
    dev = "musa:0"
    T, H, D = 512, 64, 576
    C, ROWS = 512, 50000
    g = torch.Generator().manual_seed(7)
    q = torch.randn(T, H, D, generator=g, dtype=torch.float32).to(torch.bfloat16).to(dev)
    kv = torch.randn(ROWS, D, generator=g, dtype=torch.float32).to(torch.bfloat16).to(dev)
    idx = torch.randint(0, ROWS, (T, C), generator=g).to(torch.int32).to(dev)
    # 混入一些 -1（无效候选），覆盖 skip 分支
    idx[::7, ::13] = -1
    lens = torch.full((T,), C, dtype=torch.int32, device=dev)
    lens[::5] = 137          # 覆盖 local_eff 截断分支
    scale = 0.11

    set_dsplit(0)
    ms_a, dn_a, ac_a = run(q, kv, idx, lens, scale)
    set_dsplit(1)
    ms_b, dn_b, ac_b = run(q, kv, idx, lens, scale)

    ok = True
    for name, x, y in (("max_score", ms_a, ms_b), ("denom", dn_a, dn_b), ("acc", ac_a, ac_b)):
        d = (x - y).abs()
        rel = (d / y.abs().clamp_min(1e-6)).max().item()
        same = bool(torch.equal(x, y))
        print(f"{name:10s} bitwise_equal={same}  max_abs={d.max().item():.6g}  max_rel={rel:.4g}",
              flush=True)
        if not same and d.max().item() > 1e-4:
            ok = False
    print("RESULT", "IDENTICAL" if ok else "DIFF", flush=True)


if __name__ == "__main__":
    main()
