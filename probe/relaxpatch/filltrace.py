"""QFNMX_FILLTRACE=1：延迟 N 秒后开始追踪大张量的 zero_/fill_/zeros 调用栈。"""
import os
import threading
import time
import traceback

import torch

ENABLED = os.environ.get("QFNMX_FILLTRACE", "0") == "1"
DELAY = float(os.environ.get("QFNMX_FILLTRACE_DELAY", "100"))
MIN = int(os.environ.get("QFNMX_FILLTRACE_MIN", "1000000"))

_active = [False]
_seen = {}
_installed = [False]


def _rec(op, t):
    if not _active[0] or not isinstance(t, torch.Tensor):
        return
    try:
        if t.numel() < MIN:
            return
        key = (op, tuple(t.shape), str(t.dtype))
        if _seen.get(key, 0) >= 2:
            return
        _seen[key] = _seen.get(key, 0) + 1
        st = "".join(traceback.format_stack()[-7:-1])
        print(f"QFNMX_FILL {op} shape={tuple(t.shape)} dtype={t.dtype} numel={t.numel()}\n{st}", flush=True)
    except Exception:
        pass


def install():
    if not ENABLED or _installed[0]:
        return
    _installed[0] = True

    _z = torch.zeros
    _zf = torch.Tensor.zero_
    _ff = torch.Tensor.fill_

    def zeros(*a, **kw):
        t = _z(*a, **kw)
        _rec("zeros", t)
        return t

    def zero_(self, *a, **kw):
        r = _zf(self, *a, **kw)
        _rec("zero_", self)
        return r

    def fill_(self, *a, **kw):
        r = _ff(self, *a, **kw)
        _rec("fill_", self)
        return r

    torch.zeros = zeros
    torch.Tensor.zero_ = zero_
    torch.Tensor.fill_ = fill_

    def _activate():
        time.sleep(DELAY)
        _active[0] = True
        print(f"QFNMX_FILLTRACE active after {DELAY}s", flush=True)

    threading.Thread(target=_activate, daemon=True).start()
    print(f"QFNMX_FILLTRACE installed (activates in {DELAY}s)", flush=True)
