"""QSA prefill 出口探针：打印 q/k/v/out 幅值。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/qsa/sparse_attn.py"
s = open(p).read()
if "QFNMX_QSA_OUT_PROBE" in s:
    print("already"); raise SystemExit(0)
lines = s.splitlines(True)
# 找到 sparse_gqa_fwd_interface_triton 的 return out（第 255 行附近）
start = next(i for i, L in enumerate(lines) if L.startswith("def sparse_gqa_fwd_interface_triton("))
ret = next(i for i in range(start, start + 120) if lines[i].strip() == "return out")
probe = '''    try:  # QFNMX_QSA_OUT_PROBE
        import os as _oqp

        if _oqp.environ.get("QFNMX_QSA_OUT_PROBE", "0") == "1":
            print(f"[QSA_OUT] rows={q.shape[0]} q={float(q.float().abs().max()):.3e} "
                  f"k={float(k.float().abs().max()):.3e} v={float(v.float().abs().max()):.3e} "
                  f"idx={tuple(indices.shape)} out={float(out.float().abs().max()):.3e}", flush=True)
    except Exception as _e:
        print(f"[QSA_OUT] fail {_e}", flush=True)
'''
lines.insert(ret, probe)
s2 = "".join(lines)
ast.parse(s2)
open(p, "w").write(s2)
print("qsa out probe installed at line", ret + 1)
