"""cProfile 按文件聚合（tottime + 调用次数），定位每层 3500 次调用的来源。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(P).read()
if "QFNMX_CPROF_AGG" in s:
    print("already")
    raise SystemExit(0)

hook = '''

# ===================== QFNMX_CPROF_AGG =====================
def _qfnmx_install_cprof_agg():
    import os as _os

    if _os.environ.get("QFNMX_CPROF_AGG", "0") != "1":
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
            stats = pr.getstats()
            by_file = {}
            by_func = []
            for func, (cc, nc, tt, ct, callers) in stats.items():
                fname = func.filename
                key = fname.split("/python/")[-1] if "/python/" in fname else fname
                rec = by_file.setdefault(key, [0.0, 0, 0.0])
                rec[0] += tt
                rec[1] += nc
                rec[2] += ct
                by_func.append((tt, nc, ct, key, func.name, func.lineno))
            print("[QFNMX_AGG] ===== top files by self time =====", flush=True)
            for k, (tt, nc, ct) in sorted(by_file.items(), key=lambda x: -x[1][0])[:14]:
                print(f"  self={tt*1e3:8.1f}ms calls={nc:<7d} cum={ct*1e3:8.1f}ms {k[:75]}", flush=True)
            print("[QFNMX_AGG] ===== top files by call count =====", flush=True)
            for k, (tt, nc, ct) in sorted(by_file.items(), key=lambda x: -x[1][1])[:14]:
                print(f"  calls={nc:<7d} self={tt*1e3:8.1f}ms {k[:75]}", flush=True)
            print("[QFNMX_AGG] ===== top funcs by self time =====", flush=True)
            for tt, nc, ct, key, name, lineno in sorted(by_func, key=lambda r: -r[0])[:18]:
                print(f"  self={tt*1e3:8.1f}ms calls={nc:<6d} {key.split('/')[-1]}:{lineno}({name[:34]})", flush=True)
            print("[QFNMX_AGG] ===== top funcs by call count =====", flush=True)
            for tt, nc, ct, key, name, lineno in sorted(by_func, key=lambda r: -r[1])[:18]:
                print(f"  calls={nc:<7d} self={tt*1e3:8.1f}ms {key.split('/')[-1]}:{lineno}({name[:34]})", flush=True)
            return out
        return _orig(self, *a, **kw)

    cls.forward = _wrapper


_qfnmx_install_cprof_agg()
# =================== end QFNMX_CPROF_AGG ===================
'''
open(P, "w").write(s + hook)
ast.parse(open(P).read())
print("cprof agg hook appended")
