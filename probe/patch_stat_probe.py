"""抓 os.stat 的调用栈：找出 50% CPU 在文件系统探测的真凶。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(P).read()
if "QFNMX_STAT_PROBE" in s:
    print("already")
    raise SystemExit(0)

hook = '''

# ===================== QFNMX_STAT_PROBE =====================
def _qfnmx_install_stat_probe():
    import os as _os

    if _os.environ.get("QFNMX_STAT_PROBE", "0") != "1":
        return
    import collections as _col
    import functools as _ft
    import os
    import traceback as _tb

    _orig_stat = os.stat
    _st = {"n": 0, "stacks": _col.Counter(), "on": False}

    def _stat(path, *a, **kw):
        if _st["on"]:
            _st["n"] += 1
            if _st["n"] <= 6:
                frames = _tb.extract_stack(limit=9)[:-1]
                sig = " <- ".join(
                    f"{f.filename.split('/')[-1]}:{f.lineno}({f.name})" for f in frames[-5:]
                )
                _st["stacks"][sig] += 1
        return _orig_stat(path, *a, **kw)

    os.stat = _stat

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
                print(f"[QFNMX_STAT] os.stat calls in one decode forward = {_st['n']}", flush=True)
                for k, v in _st["stacks"].most_common(6):
                    print(f"   x{v} {k}", flush=True)
                return out
        return _orig(self, *a, **kw)

    cls.forward = _wrapper


_qfnmx_install_stat_probe()
# =================== end QFNMX_STAT_PROBE ===================
'''
open(P, "w").write(s + hook)
ast.parse(open(P).read())
print("stat probe appended")
