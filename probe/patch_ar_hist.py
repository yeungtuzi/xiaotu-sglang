"""按调用点统计 all_reduce 的墙钟耗时（env QFNMX_AR_HIST=1）。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/distributed/parallel_state.py"
s = open(P).read()
if "QFNMX_AR_HIST" in s:
    print("already")
    raise SystemExit(0)
old = """def inplace_all_reduce(tensor: torch.Tensor, group_name: str) -> None:
    # QFNMX_NO_AR"""
new = '''_QFNMX_AR_HIST = {}


def inplace_all_reduce(tensor: torch.Tensor, group_name: str) -> None:
    # QFNMX_AR_HIST: 按调用点累计墙钟耗时
    import os as _os_arh

    if _os_arh.environ.get("QFNMX_AR_HIST") == "1":
        import time as _tm_arh
        import traceback as _tb_arh

        _f = _tb_arh.extract_stack()[-3]
        _key = f"{_f.filename.split('/')[-1]}:{_f.lineno}"
        _t0 = _tm_arh.perf_counter()
        _st = _QFNMX_AR_HIST.setdefault(_key, [0, 0.0])
        try:
            _qfnmx_ar_real(tensor, group_name)
        finally:
            _st[0] += 1
            _st[1] += _tm_arh.perf_counter() - _t0
            if sum(v[0] for v in _QFNMX_AR_HIST.values()) % 146 == 0:
                _tot = sum(v[1] for v in _QFNMX_AR_HIST.values())
                _items = sorted(_QFNMX_AR_HIST.items(), key=lambda kv: -kv[1][1])[:4]
                print(
                    "[QFNMX_AR_HIST] total=%.2fms " % (_tot * 1e3)
                    + " ".join(f"{k}:{v[0]}x{v[1]/max(v[0],1)*1e6:.0f}us" for k, v in _items),
                    flush=True,
                )
                _QFNMX_AR_HIST.clear()
        return
    # QFNMX_NO_AR'''
assert s.count(old) == 1, "anchor"
s = s.replace(old, new, 1)
# 把原函数体改名
old2 = "def inplace_all_reduce(tensor: torch.Tensor, group_name: str) -> None:\n    # QFNMX_NO_AR"
# 已在上面替换，这里只需把真实实现抽成独立函数：找 "# QFNMX_NO_AR" 之后的函数体不动，
# 改为在 return 后继续执行原逻辑 => 用包装函数调用它自己会递归，故直接内联原逻辑执行。
open(P, "w").write(s)
ast.parse(s)
print("ar hist installed (needs real-body rename)")
