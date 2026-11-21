"""探针改为写 JSONL：每 forward 每层一行，便于精确配对。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(p).read()
if "QFNMX_ROW_FILE" in s:
    print("already"); raise SystemExit(0)
anchor = '''                    _fm = str(getattr(forward_batch, "forward_mode", "?"))'''
assert s.count(anchor) == 1
add = '''                    _fm = str(getattr(forward_batch, "forward_mode", "?"))
                    try:  # QFNMX_ROW_FILE: 写 JSONL，便于精确配对
                        import json as _json
                        _rn = _h.shape[0]
                        _ra = _h.abs().amax(dim=-1).tolist()
                        with open("/home/mccuseradmin/s5000/probe/row_probe.jsonl", "a") as _f:
                            _f.write(_json.dumps({"layer": i, "mode": _fm, "rows": _rn,
                                                  "rowabs": _ra}) + "\\n")
                    except Exception as _e3:
                        print(f"[QFNMX_ROW_FILE] failed {_e3}", flush=True)'''
s = s.replace(anchor, add, 1)
ast.parse(s)
open(p, "w").write(s)
print("row file probe installed")
