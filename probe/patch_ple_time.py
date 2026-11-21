"""给 PLE gather / 预取加计时（env QFNMX_PLE_TIME=1）。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(P).read()
if "QFNMX_PLE_TIME" in s:
    print("already")
    raise SystemExit(0)
old = """        flat_ids = input_ids.reshape(-1).long()"""
new = """        flat_ids = input_ids.reshape(-1).long()
        # QFNMX_PLE_TIME: 统计 PLE gather 的墙钟耗时
        import os as _os_plt
        import time as _tm_plt

        _qfnmx_t0 = _tm_plt.perf_counter() if _os_plt.environ.get("QFNMX_PLE_TIME") == "1" else 0.0"""
assert s.count(old) == 1, "t0 anchor"
s = s.replace(old, new, 1)

old2 = """        if _ple_skip_in_capture():
            return output"""
new2 = """        if _ple_skip_in_capture():
            if _qfnmx_t0:
                print(
                    f"[QFNMX_PLE_TIME] skip_in_capture {( _tm_plt.perf_counter()-_qfnmx_t0)*1e3:.2f}ms",
                    flush=True,
                )
            return output"""
assert s.count(old2) == 1, "skip anchor"
s = s.replace(old2, new2, 1)
open(P, "w").write(s)
ast.parse(s)
print("ple time installed")
