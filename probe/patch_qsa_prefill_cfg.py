"""QSA prefill 大桶配置可用 QFNMX_QSA_PREFILL_CFG='BLOCK_M,warps,stages' 覆盖（扫参用）。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/qsa/sparse_attn.py"
s = open(P).read()
if "QFNMX_QSA_CFG_OVERRIDE" in s:
    print("already")
    raise SystemExit(0)
old = """_MUSA_CONFIGS = [
    (32, (32, 4, 2)),
    (256, (64, 4, 2)),
    (float("inf"), (64, 4, 2)),
]"""
new = """_MUSA_CONFIGS = [
    (32, (32, 4, 2)),
    (256, (64, 4, 2)),
    (float("inf"), (64, 4, 2)),
]

# QFNMX_QSA_CFG_OVERRIDE: 扫参用，QFNMX_QSA_PREFILL_CFG="32,8,3" 覆盖最大桶
_qfnmx_cfg_override = __import__("os").environ.get("QFNMX_QSA_PREFILL_CFG", "")
if _qfnmx_cfg_override:
    try:
        _bm, _w, _s = (int(x) for x in _qfnmx_cfg_override.split(","))
        _MUSA_CONFIGS = _MUSA_CONFIGS[:-1] + [(float("inf"), (_bm, _w, _s))]
        print(f"[QFNMX_QSA_CFG] large bucket -> {(_bm, _w, _s)}", flush=True)
    except Exception as _e:
        print(f"[QFNMX_QSA_CFG] bad cfg {_qfnmx_cfg_override!r}: {_e}", flush=True)"""
assert old in s, "anchor"
s = s.replace(old, new, 1)
open(P, "w").write(s)
ast.parse(s)
print("qsa cfg override installed")
