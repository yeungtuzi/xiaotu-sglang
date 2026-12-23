"""AR 按调用点计时（包装式，写前校验）。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/distributed/parallel_state.py"
s = open(P).read()
if "_qfnmx_ar_impl" in s:
    print("already")
    raise SystemExit(0)

old = "def inplace_all_reduce(tensor: torch.Tensor, group_name: str) -> None:"
assert s.count(old) == 1, s.count(old)
s2 = s.replace(old, "def _qfnmx_ar_impl(tensor: torch.Tensor, group_name: str) -> None:", 1)
ast.parse(s2)  # 校验后再加包装器

WRAP = '''

_QFNMX_AR_HIST = {}


def inplace_all_reduce(tensor: torch.Tensor, group_name: str) -> None:
    """QFNMX_AR_HIST: 包装 _qfnmx_ar_impl，按调用点累计墙钟耗时。"""
    import os as _os_arh

    if _os_arh.environ.get("QFNMX_AR_HIST") != "1":
        return _qfnmx_ar_impl(tensor, group_name)
    import time as _tm_arh
    import traceback as _tb_arh

    _f = _tb_arh.extract_stack()[-2]
    _key = "%s:%d" % (_f.filename.split("/")[-1], _f.lineno)
    _t0 = _tm_arh.perf_counter()
    try:
        return _qfnmx_ar_impl(tensor, group_name)
    finally:
        _st = _QFNMX_AR_HIST.setdefault(_key, [0, 0.0])
        _st[0] += 1
        _st[1] += _tm_arh.perf_counter() - _t0
        _n = sum(v[0] for v in _QFNMX_AR_HIST.values())
        if _n and _n % 146 == 0:
            _items = sorted(_QFNMX_AR_HIST.items(), key=lambda kv: -kv[1][1])[:4]
            print(
                "[QFNMX_AR_HIST] " + " ".join(
                    "%s:%dx%.0fus" % (k, v[0], v[1] / max(v[0], 1) * 1e6) for k, v in _items
                ),
                flush=True,
            )
            _QFNMX_AR_HIST.clear()
'''
s3 = s2 + WRAP
ast.parse(s3)
open(P, "w").write(s3)
print("ar hist wrapped, syntax OK")
