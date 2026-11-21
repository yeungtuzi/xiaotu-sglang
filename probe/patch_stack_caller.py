"""定位谁在频繁调用 inspect.stack()/traceback.extract_stack()（用 sys._getframe，不碰 linecache）。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(P).read()
if "QFNMX_STACKCALLER" in s:
    print("already")
    raise SystemExit(0)

hook = '''

# ===================== QFNMX_STACKCALLER =====================
def _qfnmx_install_stackcaller():
    import os as _os

    if _os.environ.get("QFNMX_STACKCALLER", "0") != "1":
        return
    import collections as _col
    import functools as _ft
    import inspect
    import sys as _sys
    import traceback as _tbx

    _st = {"on": False, "n_stack": 0, "n_tb": 0, "sig": _col.Counter()}

    def _record(tag, depth=5):
        f = _sys._getframe(2)
        parts = []
        for _ in range(depth):
            if f is None:
                break
            parts.append(
                f"{f.f_code.co_filename.split('/')[-1]}:{f.f_lineno}({f.f_code.co_name})"
            )
            f = f.f_back
        _st["sig"][tag + " " + " <- ".join(parts)] += 1

    _orig_stack = inspect.stack

    def _stack(*a, **kw):
        if _st["on"]:
            _st["n_stack"] += 1
            if _st["n_stack"] <= 4000:
                _record("inspect.stack")
        return _orig_stack(*a, **kw)

    inspect.stack = _stack

    _orig_extract = _tbx.extract_stack

    def _extract(*a, **kw):
        if _st["on"]:
            _st["n_tb"] += 1
            if _st["n_tb"] <= 4000:
                _record("traceback.extract_stack")
        return _orig_extract(*a, **kw)

    _tbx.extract_stack = _extract

    cls = globals().get("Qwen4ExpForConditionalGeneration") or globals().get(
        "Qwen4ExpModel"
    )
    _orig = cls.forward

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
            _st["step"] = _st.get("step", 0) + 1
            if _st["step"] == 4:
                _st["on"] = True
                out = _orig(self, *a, **kw)
                _st["on"] = False
                print(
                    f"[QFNMX_STACKCALLER] inspect.stack={_st['n_stack']} traceback.extract_stack={_st['n_tb']}",
                    flush=True,
                )
                for k, v in _st["sig"].most_common(8):
                    print(f"   x{v:6d} {k[:190]}", flush=True)
                return out
        return _orig(self, *a, **kw)

    cls.forward = _wrapper


_qfnmx_install_stackcaller()
# =================== end QFNMX_STACKCALLER ===================
'''
open(P, "w").write(s + hook)
ast.parse(open(P).read())
print("stack caller probe appended")
