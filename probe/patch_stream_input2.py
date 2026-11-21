"""在 ResidualStream.input()/complete() 打印 value/residual 统计（前几次）。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/layer_boundary/residual/stream.py"
s = open(p).read()
if "QFNMX_DBG_STREAM_IN2" in s:
    print("already")
    raise SystemExit(0)
probe = '''
def _qfnmx_dbg_stream(tag, value, residual):
    """QFNMX_DBG_STREAM_IN2"""
    import os as _os

    if _os.environ.get("QFNMX_PROBE", "0") != "1":
        return
    _n = globals().get("_qfnmx_stream_in_n2", 0)
    if _n >= 6:
        return
    globals()["_qfnmx_stream_in_n2"] = _n + 1
    try:
        _v = value.float() if value is not None else None
        _r = residual.float() if residual is not None else None
        print(
            "[QFNMX_DBG_STREAM] n=%d %s value=%s residual=%s"
            % (
                _n,
                tag,
                "None" if _v is None else "%.3e" % _v.std().item(),
                "None" if _r is None else "%.3e" % _r.std().item(),
            ),
            flush=True,
        )
    except Exception as e:
        print(f"[QFNMX_DBG_STREAM] failed: {e}", flush=True)


'''
i = s.index("class ResidualStream")
s = s[:i] + probe.lstrip("\n") + s[i:]

old_input = """        if self.pending is not None:
            return self.pending.for_boundary(), self.residual"""
new_input = """        if self.pending is not None:
            _qfnmx_dbg_stream("input", self.pending.for_boundary(), self.residual)
            return self.pending.for_boundary(), self.residual"""
assert old_input in s, "input anchor"
s = s.replace(old_input, new_input, 1)

old_complete = """        return self.pending.complete() if self.pending is not None else hidden"""
new_complete = """        _v = self.pending.complete() if self.pending is not None else hidden
        _qfnmx_dbg_stream("complete", _v, self.residual)
        return _v"""
assert old_complete in s, "complete anchor"
s = s.replace(old_complete, new_complete, 1)
open(p, "w").write(s)
ast.parse(s)
print("stream input/complete probe added")
