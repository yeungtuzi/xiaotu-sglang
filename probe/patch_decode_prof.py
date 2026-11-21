"""decode 瓶颈定位钩子：CPU 时间 vs GPU 等待 + torch.profiler top 表。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(P).read()
if "QFNMX_PROF_HOOK" in s:
    print("already")
    raise SystemExit(0)

hook = '''

# ===================== QFNMX_PROF_HOOK =====================
def _qfnmx_install_prof_hook():
    import os as _os

    if _os.environ.get("QFNMX_PROF", "0") != "1":
        return
    import functools as _ft
    import time as _time

    import torch as _t

    cls = globals().get("Qwen4ExpForConditionalGeneration") or globals().get(
        "Qwen4ExpModel"
    )
    if cls is None:
        return
    _orig = cls.forward
    _st = {"n": 0, "prof": None, "printed": False}

    @_ft.wraps(_orig)
    def _wrapper(self, *a, **kw):
        _st["n"] += 1
        n = _st["n"]
        if n <= 2:
            return _orig(self, *a, **kw)
        if n == 3:
            try:
                _st["prof"] = _t.profiler.profile(
                    activities=[
                        _t.profiler.ProfilerActivity.CPU,
                        _t.profiler.ProfilerActivity.CUDA,
                    ]
                )
                _st["prof"].__enter__()
                print("[QFNMX_PROF] profiler started", flush=True)
            except Exception as e:  # profiler 不可用时不阻塞
                print(f"[QFNMX_PROF] profiler unavailable: {e}", flush=True)
                _st["prof"] = None
        t0 = _time.perf_counter()
        out = _orig(self, *a, **kw)
        t1 = _time.perf_counter()
        if n >= 3:
            try:
                _t.musa.synchronize()
            except Exception:
                try:
                    _t.cuda.synchronize()
                except Exception:
                    pass
        t2 = _time.perf_counter()
        print(
            "[QFNMX_PROF] step=%d cpu=%.1fms sync_wait=%.1fms total=%.1fms"
            % (n, (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t2 - t0) * 1e3),
            flush=True,
        )
        if n >= 8 and not _st["printed"]:
            _st["printed"] = True
            p = _st.get("prof")
            if p is not None:
                try:
                    p.__exit__(None, None, None)
                except Exception:
                    pass
                try:
                    ka = p.key_averages()
                    for _sort, _tag in (
                        ("self_cpu_time_total", "CPU"),
                        ("self_cuda_time_total", "DEV"),
                    ):
                        try:
                            print(
                                f"[QFNMX_PROF] === top by {_tag} ===",
                                flush=True,
                            )
                            print(ka.table(sort_by=_sort, row_limit=30), flush=True)
                        except Exception as e:
                            print(f"[QFNMX_PROF] table {_tag} failed: {e}", flush=True)
                except Exception as e:
                    print(f"[QFNMX_PROF] key_averages failed: {e}", flush=True)
        return out

    cls.forward = _wrapper


_qfnmx_install_prof_hook()
# =================== end QFNMX_PROF_HOOK ===================
'''
s = s + hook
open(P, "w").write(s)
ast.parse(s)
print("prof hook appended")
