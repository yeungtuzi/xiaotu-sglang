"""cProfile 单步 decode：定位 CPU 235ms 的 Python 热点。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(P).read()
if "QFNMX_CPROF_HOOK" in s:
    print("already")
    raise SystemExit(0)

hook = '''

# ===================== QFNMX_CPROF_HOOK =====================
def _qfnmx_install_cprof_hook():
    import os as _os

    if _os.environ.get("QFNMX_CPROF", "0") != "1":
        return
    import cProfile as _cp
    import functools as _ft
    import io as _io
    import pstats as _ps

    cls = globals().get("Qwen4ExpForConditionalGeneration") or globals().get(
        "Qwen4ExpModel"
    )
    _orig = cls.forward
    _st = {"dec": 0, "done": False}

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
            pr = _cp.Profile()
            pr.enable()
            out = _orig(self, *a, **kw)
            pr.disable()
            buf = _io.StringIO()
            st = _ps.Stats(pr, stream=buf).sort_stats("cumulative")
            st.print_stats(35)
            print("[QFNMX_CPROF] ===== cumulative =====", flush=True)
            for line in buf.getvalue().splitlines():
                print("[QFNMX_CPROF] " + line[:150], flush=True)
            buf2 = _io.StringIO()
            _ps.Stats(pr, stream=buf2).sort_stats("tottime").print_stats(25)
            print("[QFNMX_CPROF] ===== tottime =====", flush=True)
            for line in buf2.getvalue().splitlines():
                print("[QFNMX_CPROF] " + line[:150], flush=True)
            return out
        return _orig(self, *a, **kw)

    cls.forward = _wrapper


_qfnmx_install_cprof_hook()
# =================== end QFNMX_CPROF_HOOK ===================
'''
open(P, "w").write(s + hook)
ast.parse(open(P).read())
print("cprof hook appended")
