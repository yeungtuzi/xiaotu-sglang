"""decode 第 4 步 cProfile 落盘，便于离线分析（不阻塞服务）。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(P).read()
if "QFNMX_CPROF_DUMP" in s:
    print("already")
    raise SystemExit(0)

hook = '''

# ===================== QFNMX_CPROF_DUMP =====================
def _qfnmx_install_cprof_dump():
    import os as _os

    if _os.environ.get("QFNMX_CPROF_DUMP", "0") != "1":
        return
    import cProfile as _cp
    import functools as _ft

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
            path = _os.environ.get(
                "QFNMX_CPROF_PATH", "/home/mccuseradmin/s5000/probe/dec.prof"
            )
            try:
                pr.dump_stats(path)
                print(f"[QFNMX_CPROF_DUMP] wrote {path}", flush=True)
            except Exception as e:
                print(f"[QFNMX_CPROF_DUMP] dump failed: {e}", flush=True)
            return out
        return _orig(self, *a, **kw)

    cls.forward = _wrapper


_qfnmx_install_cprof_dump()
# =================== end QFNMX_CPROF_DUMP ===================
'''
open(P, "w").write(s + hook)
ast.parse(open(P).read())
print("dump hook appended")
