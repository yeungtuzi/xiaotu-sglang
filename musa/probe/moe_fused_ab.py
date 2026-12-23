"""J320 A/B：把 tools/qfnmx_cpu_moe.py 的 bulk MoE 路径放到 GPU2 上独立跑，
对照「旧路径」与「融合路径」（MOE_FUSE/MOE_IDXK/MOE_EXPAND）的**输出一致性**与**耗时**。

不依赖服务、不碰 GPU1，可在改代码后立刻验证，避免每次 10 分钟重启。

用法（容器内，GPU2）：
  MUSA_VISIBLE_DEVICES=2 XTS_ENV_FILE=/h/probe/xts_env_probe python3.10 -u /h/probe/moe_fused_ab.py
"""
import importlib.util
import os
import sys
import time

import torch

MOD = os.environ.get("QM_MOD", "/h/probe/qfnmx_cpu_moe_new.py")
H = 5120
I = 2304
E = 384
TOPK = 6
T = 8192
dev = "musa:0"


def load_mod():
    spec = importlib.util.spec_from_file_location("qm", MOD)
    m = importlib.util.module_from_spec(spec)
    sys.modules["qm"] = m
    spec.loader.exec_module(m)
    return m


class FakeTopk:
    def __init__(self, ids, wts):
        self.topk_ids = ids
        self.topk_weights = wts


def make_layer(g):
    class L:
        pass

    l = L()
    l.layer_id = 3
    l.w13_weight = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, generator=g)
    l.w2_weight = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, generator=g)
    # e8m0：取 122..127（真实模型里 -8..-5 量级）
    l.w13_weight_scale_inv = torch.full((E, 2 * I, H // 32), 125, dtype=torch.uint8)
    l.w2_weight_scale_inv = torch.full((E, H, I // 32), 125, dtype=torch.uint8)
    return l


def setenv(d):
    with open(os.environ["XTS_ENV_FILE"], "w") as f:
        for k, v in d.items():
            f.write(f"{k}={v}\n")
    # 让模块立刻重读
    time.sleep(0.15)


_X = None


def _x():
    global _X
    if _X is None:
        _X = torch.randn(T, H, device=dev, dtype=torch.bfloat16)
    return _X


def run(m, layer, ids, wts, tag):
    x = _x()
    tk = FakeTopk(ids, wts)
    out = m.gpu_moe_forward_bulk(layer, x, tk)
    torch.musa.synchronize()
    return out


def bench(m, layer, ids, wts, n=3):
    x = _x()
    tk = FakeTopk(ids, wts)
    m.gpu_moe_forward_bulk(layer, x, tk)
    torch.musa.synchronize()
    best = 1e9
    for _ in range(n):
        t0 = time.perf_counter()
        m.gpu_moe_forward_bulk(layer, x, tk)
        torch.musa.synchronize()
        best = min(best, (time.perf_counter() - t0) * 1e3)
    return best


def main():
    os.environ.setdefault("XTS_ENV_FILE", "/h/probe/xts_env_probe")
    m = load_mod()
    g = torch.Generator().manual_seed(7)
    layer = make_layer(g)
    ids = torch.randint(0, E, (T, TOPK), generator=g).to(dev)
    wts = torch.rand((T, TOPK), generator=g).to(dev)

    base = dict(GPU_PREFILL_CHUNK="64", BMM_CHUNK="64", MOE_FP8="1", MEMFRAC="0.5",
                PIN_WEIGHTS_GB="200", PIN_SCALES="1", SPLIT_FAST="0", DENSE_ALL="0",
                GPU_PREFILL_DOUBLE="0")
    setenv(dict(base, MOE_FUSE="0", MOE_IDXK="0", MOE_EXPAND="1"))
    o0 = run(m, layer, ids, wts, "old")
    t_old = bench(m, layer, ids, wts)
    print(f"[old] {t_old:.1f} ms/层", flush=True)

    variants = {
        "old+double": dict(MOE_FUSE="0", MOE_IDXK="0", MOE_EXPAND="1", GPU_PREFILL_DOUBLE="1"),
        "fuse": dict(MOE_FUSE="1", MOE_IDXK="1", MOE_EXPAND="1"),
        "fuse+double": dict(MOE_FUSE="1", MOE_IDXK="1", MOE_EXPAND="1", GPU_PREFILL_DOUBLE="1"),
        "fuse+double+d32": dict(MOE_FUSE="1", MOE_IDXK="1", MOE_EXPAND="1",
                                GPU_PREFILL_DOUBLE="1", GPU_PREFILL_CHUNK="32", BMM_CHUNK="32"),
    }
    for name, v in variants.items():
        setenv(dict(base, **v))
        try:
            o1 = run(m, layer, ids, wts, name)
            d = (o1.float() - o0.float()).abs()
            rel = float(d.max()) / max(1e-6, float(o0.float().abs().max()))
            t = bench(m, layer, ids, wts)
            print(f"[{name}] {t:.1f} ms/层   max|Δ|={float(d.max()):.3e} rel={rel:.2e} "
                  f"speedup={t_old/t:.2f}×", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[{name}] FAILED: {type(e).__name__}: {str(e)[:300]}", flush=True)


if __name__ == "__main__":
    main()
