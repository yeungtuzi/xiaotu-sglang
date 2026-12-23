"""按行号在 sparse_gqa_fwd_interface_triton 内插入一次性探针。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/qsa/sparse_attn.py"
lines = open(p).read().splitlines(True)
if any("QFNMX_QSA_SHAPE_PROBE" in l for l in lines):
    print("already")
    raise SystemExit(0)
start = next(i for i, l in enumerate(lines) if l.startswith("def sparse_gqa_fwd_interface_triton"))
target = next(i for i in range(start, len(lines)) if "_get_best_config(total_q)" in lines[i])
probe = '''    # QFNMX_QSA_SHAPE_PROBE: 一次性打印真实形状/grid
    _os_q = __import__("os")
    if _os_q.environ.get("QFNMX_QSA_SHAPE_PROBE") == "1" and not globals().get("_qsa_probe_done"):
        globals()["_qsa_probe_done"] = True
        print(f"[QSA_SHAPE] q={tuple(q.shape)} k={tuple(k.shape)} v={tuple(v.shape)} "
              f"idx={tuple(indices.shape)} max_seqlen_k={max_seqlen_k} total_q={total_q} "
              f"q_stride={q.stride()} k_stride={k.stride()} idx_stride={indices.stride()} "
              f"q_dtype={q.dtype} k_dtype={k.dtype} idx_dtype={indices.dtype}", flush=True)
'''
lines.insert(target + 1, probe)
s2 = "".join(lines)
ast.parse(s2)
open(p, "w").write(s2)
print(f"probe inserted after line {target+1}")
