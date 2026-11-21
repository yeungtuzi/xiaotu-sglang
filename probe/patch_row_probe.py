"""探针增加逐行 absmax 曲线（rows<=128 时），用于 prefill vs decode 逐位置对比。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(p).read()
if "QFNMX_ROW_PROBE" in s:
    print("already"); raise SystemExit(0)
anchor = '''                    _fm = str(getattr(forward_batch, "forward_mode", "?"))'''
assert s.count(anchor) == 1, s.count(anchor)
add = '''                    _fm = str(getattr(forward_batch, "forward_mode", "?"))
                    try:
                        _rn = _h.shape[0]
                        if _rn <= 128:
                            _ra = _h.abs().amax(dim=-1)
                            _vals = ",".join(f"{v:.4e}" for v in _ra.tolist())
                            print(f"[QFNMX_ROW_PROBE] layer={i} mode={_fm} rows={_rn} "
                                  f"rowabs=[{_vals}]", flush=True)
                    except Exception as _e2:
                        print(f"[QFNMX_ROW_PROBE] failed {_e2}", flush=True)'''
s = s.replace(anchor, add, 1)
ast.parse(s)
open(p, "w").write(s)
print("row probe installed")
