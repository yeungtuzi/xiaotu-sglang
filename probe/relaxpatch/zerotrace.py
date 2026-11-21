"""QFNMX_ZEROTRACE=1：记录大块 torch.zeros / zeros_like 的调用栈（找 67MB int32 清零）。"""
import os
import traceback

import torch

ENABLED = os.environ.get("QFNMX_ZEROTRACE", "0") == "1"
MIN_ELEMS = int(os.environ.get("QFNMX_ZEROTRACE_MIN", "1000000"))
_seen = {}
_installed = [False]


def install():
    if not ENABLED or _installed[0]:
        return
    _installed[0] = True
    _zeros = torch.zeros
    _zl = torch.zeros_like

    def zeros(*a, **kw):
        t = _zeros(*a, **kw)
        try:
            if t.numel() >= MIN_ELEMS:
                key = (str(tuple(t.shape)), str(t.dtype))
                if _seen.get(key, 0) < 2:
                    _seen[key] = _seen.get(key, 0) + 1
                    st = "".join(traceback.format_stack()[-6:-1])
                    print(f"QFNMX_ZERO {key} numel={t.numel()}\n{st}", flush=True)
        except Exception:
            pass
        return t

    def zeros_like(*a, **kw):
        t = _zl(*a, **kw)
        try:
            if t.numel() >= MIN_ELEMS:
                key = ("like:" + str(tuple(t.shape)), str(t.dtype))
                if _seen.get(key, 0) < 2:
                    _seen[key] = _seen.get(key, 0) + 1
                    st = "".join(traceback.format_stack()[-7:-1])
                    print(f"QFNMX_ZERO {key} numel={t.numel()}\n{st}", flush=True)
        except Exception:
            pass
        return t

    torch.zeros = zeros
    torch.zeros_like = zeros_like
    print("QFNMX_ZEROTRACE installed", flush=True)
