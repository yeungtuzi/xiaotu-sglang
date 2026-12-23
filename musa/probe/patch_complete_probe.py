"""Contribution.complete 与 record 尾部的打点。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/layer_boundary/residual/stream.py"
s = open(P).read()

if "QFNMX_DBG_COMPLETE" not in s:
    old = """    def complete(self):
        if isinstance(self.owed, DeclaredSum):
            value = self.owed.complete(self.value)"""
    new = """    def complete(self):
        # QFNMX_DBG_COMPLETE
        import os as _os

        _dbg = _os.environ.get("QFNMX_PROBE", "0") == "1"
        if _dbg:
            _n = globals().get("_qfnmx_complete_n", 0)
            if _n < 6:
                globals()["_qfnmx_complete_n"] = _n + 1
                try:
                    _v = self.value.float() if self.value is not None else None
                    print(
                        "[QFNMX_DBG_COMPLETE] n=%d before=%s owed=%s"
                        % (
                            _n,
                            "None" if _v is None else "%.4e" % _v.std().item(),
                            type(self.owed).__name__,
                        ),
                        flush=True,
                    )
                except Exception as e:
                    print(f"[QFNMX_DBG_COMPLETE] failed: {e}", flush=True)
        if isinstance(self.owed, DeclaredSum):
            value = self.owed.complete(self.value)"""
    assert old in s, "complete anchor"
    s = s.replace(old, new, 1)

if "QFNMX_DBG_RECORD2" not in s:
    old2 = """        self.pending = contribution"""
    new2 = """        # QFNMX_DBG_RECORD2
        import os as _os2

        if _os2.environ.get("QFNMX_PROBE", "0") == "1":
            _n2 = globals().get("_qfnmx_record_n2", 0)
            if _n2 < 6:
                globals()["_qfnmx_record_n2"] = _n2 + 1
                try:
                    _t = contribution.value
                    _ts = "None" if _t is None else "%.4e" % _t.float().std().item()
                    print(
                        "[QFNMX_DBG_RECORD2] n=%d value_std=%s owed=%s"
                        % (_n2, _ts, type(contribution.owed).__name__),
                        flush=True,
                    )
                except Exception as e:
                    print(f"[QFNMX_DBG_RECORD2] failed: {e}", flush=True)
        self.pending = contribution"""
    assert old2 in s, "record anchor"
    s = s.replace(old2, new2, 1)

open(P, "w").write(s)
ast.parse(s)
print("complete/record probes added")
