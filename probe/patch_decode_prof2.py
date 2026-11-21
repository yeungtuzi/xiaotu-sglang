"""decode-only profiler：按调用次数与自耗 CPU 双视图，定位重复热点。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(P).read()
if "QFNMX_PROF_HOOK2" in s:
    print("already")
    raise SystemExit(0)

hook = '''

# ===================== QFNMX_PROF_HOOK2 =====================
def _qfnmx_install_prof_hook2():
    import os as _os

    if _os.environ.get("QFNMX_PROF2", "0") != "1":
        return
    import functools as _ft
    import time as _time

    import torch as _t

    cls = globals().get("Qwen4ExpForConditionalGeneration") or globals().get(
        "Qwen4ExpModel"
    )
    _orig = cls.forward
    _st = {"dec": 0, "prof": None, "done": False}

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
        if is_dec and _st["dec"] == 4 and _st["prof"] is None and not _st["done"]:
            try:
                _st["prof"] = _t.profiler.profile(
                    activities=[
                        _t.profiler.ProfilerActivity.CPU,
                        _t.profiler.ProfilerActivity.CUDA,
                    ]
                )
                _st["prof"].__enter__()
                print("[QFNMX_PROF2] started at decode step 4", flush=True)
            except Exception as e:
                print(f"[QFNMX_PROF2] profiler unavailable: {e}", flush=True)
                _st["done"] = True
        t0 = _time.perf_counter()
        out = _orig(self, *a, **kw)
        t1 = _time.perf_counter()
        if is_dec and _st["prof"] is not None:
            try:
                _t.musa.synchronize()
            except Exception:
                pass
            t2 = _time.perf_counter()
            print(
                "[QFNMX_PROF2] dec_step=%d cpu=%.1fms wait=%.1fms"
                % (_st["dec"], (t1 - t0) * 1e3, (t2 - t1) * 1e3),
                flush=True,
            )
            if _st["dec"] >= 8 and not _st["done"]:
                _st["done"] = True
                p = _st["prof"]
                try:
                    p.__exit__(None, None, None)
                except Exception:
                    pass
                ka = p.key_averages()
                rows = []
                for e in ka:
                    try:
                        rows.append(
                            (
                                e.key,
                                int(e.count),
                                e.self_cpu_time_total / 1e3,  # ms
                                e.self_device_time_total / 1e3 if hasattr(e, "self_device_time_total") else 0.0,
                            )
                        )
                    except Exception:
                        pass
                print("[QFNMX_PROF2] ===== top 25 by CPU ms =====", flush=True)
                for k, c, cpu, dev in sorted(rows, key=lambda r: -r[2])[:25]:
                    print(f"  {cpu:9.1f}ms  n={c:<7d} dev={dev:8.1f}ms  {k[:70]}", flush=True)
                print("[QFNMX_PROF2] ===== top 25 by count =====", flush=True)
                for k, c, cpu, dev in sorted(rows, key=lambda r: -r[1])[:25]:
                    print(f"  n={c:<7d} {cpu:9.1f}ms  dev={dev:8.1f}ms  {k[:70]}", flush=True)
        return out

    cls.forward = _wrapper


_qfnmx_install_prof_hook2()
# =================== end QFNMX_PROF_HOOK2 ===================
'''
open(P, "w").write(s + hook)
ast.parse(open(P).read())
print("prof hook2 appended")
