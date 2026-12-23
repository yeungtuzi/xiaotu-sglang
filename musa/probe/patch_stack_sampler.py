"""采样分析器：后台线程每 0.5ms 抓主线程 Python 栈，统计热点行。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(P).read()
if "QFNMX_SAMPLER" in s:
    print("already")
    raise SystemExit(0)

hook = '''

# ===================== QFNMX_SAMPLER =====================
def _qfnmx_install_sampler():
    import os as _os

    if _os.environ.get("QFNMX_SAMPLER", "0") != "1":
        return
    import collections as _col
    import functools as _ft
    import sys as _sys
    import threading as _th
    import time as _time

    cls = globals().get("Qwen4ExpForConditionalGeneration") or globals().get(
        "Qwen4ExpModel"
    )
    _orig = cls.forward
    _st = {
        "thread": None,
        "stop": False,
        "counts": _col.Counter(),
        "lines": _col.Counter(),
        "steps": 0,
        "printed": False,
    }

    def _find_batch(a, kw):
        if "forward_batch" in kw:
            return kw["forward_batch"]
        for x in a:
            if hasattr(x, "forward_mode"):
                return x
        return None

    def _sampler(main_id):
        while not _st["stop"]:
            fr = _sys._current_frames().get(main_id)
            if fr is not None:
                func = fr.f_code.co_name
                fname = fr.f_code.co_filename
                lineno = fr.f_lineno
                short = fname.split("/sglang/")[-1]
                _st["counts"][f"{short}:{lineno}({func[:26]})"] += 1
            _time.sleep(0.0005)

    @_ft.wraps(_orig)
    def _wrapper(self, *a, **kw):
        fb = _find_batch(a, kw)
        is_dec = bool(fb is not None and fb.forward_mode.is_decode())
        if is_dec:
            _st["steps"] += 1
            if _st["steps"] == 3 and _st["thread"] is None:
                t = _th.Thread(
                    target=_sampler, args=(_th.main_thread().ident,), daemon=True
                )
                t.start()
                _st["thread"] = t
                print("[QFNMX_SAMPLER] sampling started", flush=True)
            if _st["steps"] == 10 and not _st["printed"]:
                _st["printed"] = True
                _st["stop"] = True
                tot = sum(_st["counts"].values())
                print(f"[QFNMX_SAMPLER] samples={tot}", flush=True)
                for k, v in _st["counts"].most_common(35):
                    print(f"   {v:6d} ({v/max(tot,1)*100:5.1f}%)  {k}", flush=True)
        return _orig(self, *a, **kw)

    cls.forward = _wrapper


_qfnmx_install_sampler()
# =================== end QFNMX_SAMPLER ===================
'''
open(P, "w").write(s + hook)
ast.parse(open(P).read())
print("sampler appended")
