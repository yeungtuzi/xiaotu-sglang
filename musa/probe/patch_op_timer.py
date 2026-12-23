"""TorchDispatchMode 统计一步 decode：每个算子的次数 + CPU 累计时间。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(P).read()
if "QFNMX_OP_TIMER" in s:
    print("already")
    raise SystemExit(0)

hook = '''

# ===================== QFNMX_OP_TIMER =====================
def _qfnmx_install_op_timer():
    import os as _os

    if _os.environ.get("QFNMX_OP_TIMER", "0") != "1":
        return
    import collections as _col
    import functools as _ft
    import time as _time

    import torch as _t
    from torch.utils._python_dispatch import TorchDispatchMode

    cls = globals().get("Qwen4ExpForConditionalGeneration") or globals().get(
        "Qwen4ExpModel"
    )
    _orig = cls.forward
    _st = {"dec": 0, "done": False}

    class _Timer(TorchDispatchMode):
        def __init__(self):
            self.cnt = _col.Counter()
            self.tot = _col.Counter()
            self.callers = {}

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            name = func.name() if hasattr(func, "name") else str(func)
            t0 = _time.perf_counter()
            out = func(*args, **(kwargs or {}))
            dt = _time.perf_counter() - t0
            self.cnt[name] += 1
            self.tot[name] += dt
            if name in ("aten::mm", "aten::view", "aten::mul.Tensor"):
                try:
                    import inspect as _insp

                    fr = _insp.stack()[1]
                    self.callers.setdefault(name, _col.Counter())[
                        f"{fr.filename.split('/')[-1]}:{fr.lineno}"
                    ] += 1
                except Exception:
                    pass
            return out

    def _find_batch(a, kw):
        if "forward_batch" in kw:
            return kw["forward_batch"]
        for x in a:
            if hasattr(x, "forward_mode"):
                return x
        return None

    @_ft.wraps(_orig)
    def _wrapper(self, *a, **kw):
        fb = _find_batch(a, kw)
        is_dec = bool(fb is not None and fb.forward_mode.is_decode())
        if is_dec:
            _st["dec"] += 1
        if is_dec and _st["dec"] == 4 and not _st["done"]:
            _st["done"] = True
            tm = _Timer()
            t0 = _time.perf_counter()
            with tm:
                out = _orig(self, *a, **kw)
            wall = _time.perf_counter() - t0
            total = sum(tm.tot.values())
            print(
                f"[QFNMX_OP_TIMER] ops={sum(tm.cnt.values())} op_time={total*1e3:.1f}ms wall={wall*1e3:.1f}ms",
                flush=True,
            )
            print("[QFNMX_OP_TIMER] top by total CPU:", flush=True)
            for k, v in tm.tot.most_common(20):
                print(
                    f"   {v*1e3:8.1f}ms n={tm.cnt[k]:<6d} avg={v/tm.cnt[k]*1e6:6.1f}us  {k}",
                    flush=True,
                )
            for k, c in tm.callers.items():
                print(f"[QFNMX_OP_TIMER] callers of {k}: {c.most_common(4)}", flush=True)
            return out
        return _orig(self, *a, **kw)

    cls.forward = _wrapper


_qfnmx_install_op_timer()
# =================== end QFNMX_OP_TIMER ===================
'''
open(P, "w").write(s + hook)
ast.parse(open(P).read())
print("op timer appended")
