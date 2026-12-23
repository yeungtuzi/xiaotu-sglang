"""在 MoE 分发处插桩：记录每次的 token 数与耗时（env QFNMX_MOEP=1）。"""
import ast
F = "/home/mccuseradmin/s5000/sglang-qsa/python/sglang/srt/layers/moe/moe_runner/triton.py"
s = open(F).read()
if "QFNMX_MOEP" in s:
    print("already"); raise SystemExit
marker = '@register_fused_func("none", "triton")'
assert marker in s
probe = '''# ---- QFNMX MoE 插桩（env QFNMX_MOEP=1）----
import os as _os, time as _time
_MOEP = _os.environ.get("QFNMX_MOEP") == "1"
_MOEP_ACC = {"n": 0, "ms": 0.0, "tok": 0}


def _moep_report(tag, T, ms):
    if not _MOEP:
        return
    a = _MOEP_ACC
    a["n"] += 1; a["ms"] += ms; a["tok"] += T
    if a["n"] % 24 == 0:
        import torch
        try:
            torch.musa.synchronize()
        except Exception:
            pass
        print(f"[MOEP] {tag} n={a['n']} avgT={a['tok']/a['n']:.0f} "
              f"avg_ms={a['ms']/a['n']:.2f} us_per_tok={a['ms']*1000/max(a['tok'],1):.2f}", flush=True)


'''
s = s.replace(marker, probe + marker, 1)
# 在最外层 fused_exp 函数体里包时间
old = '''        return StandardCombineInput(hidden_states=mxfp4_moe_decode('''
assert old in s
open(F, "w").write(s)
ast.parse(open(F).read())
print("probe inserted (report-only)")
