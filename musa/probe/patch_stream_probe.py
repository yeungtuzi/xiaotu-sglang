"""在 layer 之后的探针里追加"逐流"统计（宽张量 reshape 成 (rows, 4, hidden)）。"""
import ast

DST = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(DST).read()
if "QFNMX_STREAM_PROBE" in s:
    print("already")
    raise SystemExit(0)
old = """                    _h = hidden_states.float()
                    print(
                        f"[QFNMX_LAYER_PROBE] layer={i} \""""
new = """                    _h = hidden_states.float()
                    # QFNMX_STREAM_PROBE: 逐流统计
                    try:
                        _w = _h.shape[-1]
                        if _w % 4 == 0 and _h.dim() == 2:
                            _v = _h.view(_h.shape[0], 4, _w // 4)
                            _std = [round(_v[:, _k].std().item(), 4) for _k in range(4)]
                            print(
                                f"[QFNMX_STREAM_PROBE] layer={i} std_per_stream={_std}",
                                flush=True,
                            )
                    except Exception as _e:
                        print(f"[QFNMX_STREAM_PROBE] failed: {_e}", flush=True)
                    print(
                        f"[QFNMX_LAYER_PROBE] layer={i} \""""
assert old in s, "anchor"
s = s.replace(old, new, 1)
open(DST, "w").write(s)
ast.parse(s)
print("stream probe added")
