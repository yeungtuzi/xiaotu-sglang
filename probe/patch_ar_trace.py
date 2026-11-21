"""统计图内 all_reduce 的调用来源（前 12 次）。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/distributed/parallel_state.py"
s = open(P).read()
if "QFNMX_AR_TRACE" in s:
    print("already")
    raise SystemExit(0)
old = "def inplace_all_reduce(tensor: torch.Tensor, group_name: str) -> None:"
new = """def inplace_all_reduce(tensor: torch.Tensor, group_name: str) -> None:
    # QFNMX_AR_TRACE: 统计 AR 调用来源（图捕获期打印前 N 次）
    import os as _os_art

    if _os_art.environ.get("QFNMX_AR_TRACE") == "1":
        global _qfnmx_ar_seen
        try:
            _qfnmx_ar_seen
        except NameError:
            _qfnmx_ar_seen = 0
        if _qfnmx_ar_seen < 12:
            _qfnmx_ar_seen += 1
            import traceback as _tb_art

            _st = _tb_art.extract_stack()[-5:-1]
            _sig = " <- ".join(
                f"{_f.filename.split('/')[-1]}:{_f.lineno}" for _f in _st
            )
            print(f"[QFNMX_AR_TRACE] {_qfnmx_ar_seen} {_sig}", flush=True)"""
assert old in s, "anchor"
s = s.replace(old, new, 1)
open(P, "w").write(s)
ast.parse(open(P).read())
print("ar trace installed")
