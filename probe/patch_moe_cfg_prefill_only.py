"""QFNMX_MOE_CFG 只对 prefill（M>=阈值）生效，decode 保持默认配置。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py"
s = open(P).read()
if "QFNMX_MOE_CFG_PREFILL_ONLY" in s:
    print("already")
    raise SystemExit(0)
old = """    _ov = os.environ.get("QFNMX_MOE_CFG", "")
    if _ov and (use_int8_w8a16 or use_int4_w4a16):"""
new = """    _ov = os.environ.get("QFNMX_MOE_CFG", "")
    # QFNMX_MOE_CFG_PREFILL_ONLY: 只在大 M（prefill）时覆盖，decode 保持默认
    if _ov:
        _thr = int(os.environ.get("QFNMX_MOE_CFG_MIN_M", "512") or 0)
        if A.shape[0] < _thr:
            _ov = ""
    if _ov and (use_int8_w8a16 or use_int4_w4a16):"""
assert old in s, "anchor"
s = s.replace(old, new, 1)
open(P, "w").write(s)
ast.parse(s)
print("prefill-only override installed")
