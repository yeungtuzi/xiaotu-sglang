"""MoE 配置覆盖：MIN_M<0 表示只对 decode（小 M）生效。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/kernels/ops/moe/fused_moe_triton_kernels.py"
s = open(P).read()
if "QFNMX_MOE_CFG_MAXM" in s:
    print("already")
    raise SystemExit(0)

old = """        _thr = int(os.environ.get("QFNMX_MOE_CFG_MIN_M", "512") or 0)
        if A.shape[0] < _thr:
            _ov = \"\""""
new = """        _thr = int(os.environ.get("QFNMX_MOE_CFG_MIN_M", "512") or 0)
        if _thr < 0:
            # QFNMX_MOE_CFG_MAXM: 负数 = 只对 decode（M < |thr|）生效
            if A.shape[0] >= -_thr:
                _ov = ""
        elif A.shape[0] < _thr:
            _ov = \"\""""
assert old in s, "gate anchor"
s = s.replace(old, new, 1)
open(P, "w").write(s)
ast.parse(s)
print("moe cfg maxm gate installed")
