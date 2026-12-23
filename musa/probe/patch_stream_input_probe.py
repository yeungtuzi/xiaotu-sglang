"""在 ResidualStream.input() 打印 value/residual/sum 统计（前几次）。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/layer_boundary/residual/stream.py"
s = open(p).read()
if "QFNMX_DBG_STREAM_IN" in s:
    print("already")
    raise SystemExit(0)
old = """        return value.clone() if self.residual is None else value + self.residual"""
new = """        _res = value.clone() if self.residual is None else value + self.residual
        # QFNMX_DBG_STREAM_IN
        import os as _os

        if _os.environ.get("QFNMX_PROBE", "0") == "1":
            _n = globals().get("_qfnmx_stream_in_n", 0)
            if _n < 4:
                globals()["_qfnmx_stream_in_n"] = _n + 1
                try:
                    _v = value.float()
                    _r = None if self.residual is None else self.residual.float()
                    _s = _res.float()
                    _w = _s.shape[-1]
                    _per = []
                    if _s.dim() == 2 and _w % 4 == 0:
                        _vv = _s.view(_s.shape[0], 4, _w // 4)
                        _per = [round(_vv[:, _k].std().item(), 4) for _k in range(4)]
                    print(
                        "[QFNMX_DBG_STREAM_IN] n=%d value=%.3e residual=%s sum=%.3e per_stream=%s"
                        % (
                            _n,
                            _v.std().item(),
                            "None" if _r is None else "%.3e" % _r.std().item(),
                            _s.std().item(),
                            _per,
                        ),
                        flush=True,
                    )
                except Exception as e:
                    print(f"[QFNMX_DBG_STREAM_IN] failed: {e}", flush=True)
        return _res"""
assert old in s, "anchor"
s = s.replace(old, new, 1)
open(p, "w").write(s)
ast.parse(s)
print("stream input probe added")
