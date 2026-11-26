import shutil, sys
MARK = "# === QFNMX side timing safe (J216) ==="
B = "/h/sglang-qsa/python/sglang/srt/layers/attention/deepseek_v4_backend.py"
M = "/h/sglang-qsa/python/sglang/srt/models/deepseek_v4.py"

bs = open(B).read()
if MARK not in bs:
    shutil.copy2(B, B + ".bak_side_j216")
    open(B, "a").write("\n\n" + MARK + """
_QFN_SIDE_EV = {}
if __import__("os").environ.get("QFNMX_SIDE_TIMING") == "1":
    def _qfn_side_wrap(cls, name, label):
        _orig = getattr(cls, name, None)
        if _orig is None:
            return
        def _w(*a, **k):
            _e0 = torch.musa.Event(enable_timing=True)
            _e0.record()
            _r = _orig(*a, **k)
            _e1 = torch.musa.Event(enable_timing=True)
            _e1.record()
            _QFN_SIDE_EV.setdefault(label, []).append((_e0, _e1))
            return _r
        setattr(cls, name, _w)
    _qfn_side_wrap(DeepseekV4AttnBackend, "forward_low_ratio_sources", "low_ratio")
    _qfn_side_wrap(DeepseekV4AttnBackend, "forward_core_compressor", "compressor")
""")
    print("patched backend")

ms = open(M).read()
if "[side-print]" not in ms:
    shutil.copy2(M, M + ".bak_side_j216")
    old = """                    for _nn, _dd in _QFN_CHILD_EV.items():"""
    assert ms.count(old) == 1
    add = """                    try:
                        import sys as _sys
                        _bk = _sys.modules.get("sglang.srt.layers.attention.deepseek_v4_backend")
                        if _bk is not None:
                            for _k, _lst in getattr(_bk, "_QFN_SIDE_EV", {}).items():
                                _vv = _ms(_lst[-40:])
                                if _vv:
                                    print(f"[side-print] {_k} mean={sum(_vv)/len(_vv):.1f} ms/call n={len(_vv)}", flush=True)
                            _bk._QFN_SIDE_EV.clear()
                    except Exception:
                        pass
""" + old
    ms = ms.replace(old, add, 1)
    open(M, "w").write(ms)
    print("patched model")
