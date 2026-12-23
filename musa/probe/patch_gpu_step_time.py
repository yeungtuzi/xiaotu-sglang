"""用 MUSA Event 测整步纯 GPU 时间（CPU 不计），给出 decode 的 GPU 上限。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(P).read()
if "QFNMX_GPU_STEP" in s:
    print("already")
    raise SystemExit(0)

hook = '''

# ===================== QFNMX_GPU_STEP =====================
def _qfnmx_install_gpu_step():
    import os as _os

    if _os.environ.get("QFNMX_GPU_STEP", "0") != "1":
        return
    import functools as _ft
    import time as _time

    import torch as _t

    cls = globals().get("Qwen4ExpForConditionalGeneration") or globals().get(
        "Qwen4ExpModel"
    )
    _orig = cls.forward
    _st = {"dec": 0, "t": 0.0, "cpu": 0.0, "n": 0, "ev": None}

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
        if not is_dec:
            return _orig(self, *a, **kw)
        _st["dec"] += 1
        if _st["dec"] < 3:
            return _orig(self, *a, **kw)
        if _st["ev"] is None:
            _st["ev"] = (_t.musa.Event(enable_timing=True), _t.musa.Event(enable_timing=True))
        s_ev, e_ev = _st["ev"]
        s_ev.record()
        t0 = _time.perf_counter()
        out = _orig(self, *a, **kw)
        t1 = _time.perf_counter()
        e_ev.record()
        _st["cpu"] += t1 - t0
        _st["n"] += 1
        if _st["n"] >= 10:
            _t.musa.synchronize()
            _st["t"] += s_ev.elapsed_time(e_ev)
            gpu_ms = _st["t"] / _st["n"]
            cpu_ms = _st["cpu"] / _st["n"] * 1e3
            print(
                "[QFNMX_GPU_STEP] steps=%d gpu=%.1fms/step cpu=%.1fms/step "
                "gpu_only_tok_s=%.1f"
                % (_st["n"], gpu_ms, cpu_ms, 1000.0 / gpu_ms if gpu_ms > 0 else 0),
                flush=True,
            )
            _st.update({"t": 0.0, "cpu": 0.0, "n": 0})
        return out

    cls.forward = _wrapper


_qfnmx_install_gpu_step()
# =================== end QFNMX_GPU_STEP ===================
'''
open(P, "w").write(s + hook)
ast.parse(open(P).read())
print("gpu step hook appended")
