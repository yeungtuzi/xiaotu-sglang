"""QFNMX_ALLOCTRACE=1：统计每步 torch.zeros/fill_/zero_ 的调用与字节数（找 KernelFill 大户）。"""
import os
import time
from collections import defaultdict

import torch

ENABLED = os.environ.get("QFNMX_ALLOCTRACE", "0") == "1"
OUT = os.environ.get("QFNMX_ALLOCTRACE_OUT", "/home/mccuseradmin/s5000/tmp/alloctrace.csv")

_stats = defaultdict(lambda: [0, 0])   # (op, shape) -> [count, bytes]
_installed = [False]


def _fmt(t):
    return "x".join(str(s) for s in tuple(t.shape)) + ":" + str(t.dtype).replace("torch.", "")


def _rec(op, t):
    if not isinstance(t, torch.Tensor):
        return
    try:
        key = (op, _fmt(t)[:80])
        n = t.numel() * t.element_size()
        _stats[key][0] += 1
        _stats[key][1] += n
    except Exception:
        pass


def dump(tag=""):
    if not ENABLED or not _stats:
        return
    import csv

    try:
        new = not os.path.exists(OUT)
        with open(OUT, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["ts", "op", "shape", "count", "mb"])
            for (op, shape), (cnt, nb) in sorted(_stats.items(), key=lambda kv: -kv[1][1])[:40]:
                w.writerow([round(time.time(), 1), op, shape, cnt, round(nb / 1e6, 3)])
    except Exception as e:
        print(f"QFNMX_ALLOCTRACE dump fail: {e}", flush=True)
    top = sorted(_stats.items(), key=lambda kv: -kv[1][1])[:8]
    print(
        f"QFNMX_ALLOCTRACE {tag} "
        + " | ".join(f"{op}:{sh[:28]} n={c} {b/1e6:.1f}MB" for (op, sh), (c, b) in top),
        flush=True,
    )
    _stats.clear()


def install():
    if not ENABLED or _installed[0]:
        return
    _installed[0] = True

    _zeros = torch.zeros

    def zeros(*a, **kw):
        t = _zeros(*a, **kw)
        _rec("zeros", t)
        return t

    torch.zeros = zeros

    _fill = torch.Tensor.fill_
    def fill_(self, v):
        r = _fill(self, v)
        _rec("fill_", self)
        return r

    torch.Tensor.fill_ = fill_

    _zero = torch.Tensor.zero_
    def zero_(self):
        r = _zero(self)
        _rec("zero_", self)
        return r

    torch.Tensor.zero_ = zero_

    print("QFNMX_ALLOCTRACE installed", flush=True)
