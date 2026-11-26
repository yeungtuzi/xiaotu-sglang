import shutil, sys

MARK = "# === QFNMX side timing (J215) ==="
B = "/h/sglang-qsa/python/sglang/srt/layers/attention/deepseek_v4_backend.py"
M = "/h/sglang-qsa/python/sglang/srt/models/deepseek_v4.py"

def ensure(path, code):
    s = open(path).read()
    if MARK in s:
        print("already", path); return
    shutil.copy2(path, path + ".bak_side_j215")
    open(path, "a").write("\n\n" + MARK + "\n" + code + "\n")
    print("patched", path)

common = '''
_QFN_SIDE_EV = {}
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
        _lst = _QFN_SIDE_EV.setdefault(label, [])
        _lst.append((_e0, _e1))
        if len(_lst) >= 40:
            torch.musa.synchronize()
            _v = []
            for _pair in _lst[-40:]:
                try:
                    _v.append(_pair[0].elapsed_time(_pair[1]))
                except Exception:
                    pass
            if _v:
                print(f"[side] {label} mean={sum(_v)/len(_v):.1f} ms/call n={len(_v)}", flush=True)
            _lst.clear()
        return _r
    setattr(cls, name, _w)
'''

backend_code = common + '''
if __import__("os").environ.get("QFNMX_SIDE_TIMING") == "1":
    _qfn_side_wrap(DeepseekV4AttnBackend, "forward_low_ratio_sources", "low_ratio_sources")
    _qfn_side_wrap(DeepseekV4AttnBackend, "forward_core_compressor", "core_compressor")
'''
model_code = common + '''
if __import__("os").environ.get("QFNMX_SIDE_TIMING") == "1":
    _qfn_side_wrap(MQALayer, "_compute_kv_to_cache", "kv_to_cache")
'''
ensure(B, backend_code)
ensure(M, model_code)
