"""TorchDispatchMode 统计一步 decode 的 aten 算子次数（含按模块归属）。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(P).read()
if "QFNMX_OP_COUNT" in s:
    print("already")
    raise SystemExit(0)

hook = '''

# ===================== QFNMX_OP_COUNT =====================
def _qfnmx_install_op_counter():
    import os as _os

    if _os.environ.get("QFNMX_OP_COUNT", "0") != "1":
        return
    import collections as _col
    import functools as _ft

    import torch as _t
    from torch.utils._python_dispatch import TorchDispatchMode

    cls = globals().get("Qwen4ExpForConditionalGeneration") or globals().get(
        "Qwen4ExpModel"
    )
    _orig = cls.forward
    _st = {"dec": 0, "done": False}

    class _Counter(TorchDispatchMode):
        def __init__(self):
            self.c = _col.Counter()

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.c[func.name() if hasattr(func, "name") else str(func)] += 1
            return func(*args, **(kwargs or {}))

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
            cnt = _Counter()
            with cnt:
                out = _orig(self, *a, **kw)
            tot = sum(cnt.c.values())
            print(f"[QFNMX_OP_COUNT] total aten ops in one decode step = {tot}", flush=True)
            print("[QFNMX_OP_COUNT] top 26 by count:", flush=True)
            for k, v in cnt.c.most_common(26):
                print(f"   {v:7d}  {k}", flush=True)
            print("[QFNMX_OP_COUNT] op families:", flush=True)
            fam = _col.Counter()
            for k, v in cnt.c.items():
                base = k.split(".")[0]
                fam[base] += v
            for k, v in fam.most_common(12):
                print(f"   {v:7d}  {k}", flush=True)
            return out
        return _orig(self, *a, **kw)

    cls.forward = _wrapper


_qfnmx_install_op_counter()
# =================== end QFNMX_OP_COUNT ===================
'''
open(P, "w").write(s + hook)
ast.parse(open(P).read())
print("op counter appended")
