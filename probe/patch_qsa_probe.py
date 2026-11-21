"""在 sparse_gqa_fwd_interface_triton 里加一次性探针：打印 topk/形状/网格。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/qsa/sparse_attn.py"
s = open(p).read()
if "QFNMX_QSA_SHAPE_PROBE" in s:
    print("already")
    raise SystemExit(0)
old = """    block_m = max(16, triton.next_power_of_2(group_size))
    block_n, warps, stages = _get_best_config(total_q)"""
new = """    block_m = max(16, triton.next_power_of_2(group_size))
    block_n, warps, stages = _get_best_config(total_q)
    # QFNMX_QSA_SHAPE_PROBE: 一次性打印真实形状/grid
    _os_q = __import__("os")
    if _os_q.environ.get("QFNMX_QSA_SHAPE_PROBE") == "1" and not globals().get("_qsa_probe_done"):
        globals()["_qsa_probe_done"] = True
        print(f"[QSA_SHAPE] q={tuple(q.shape)} k={tuple(k.shape)} v={tuple(v.shape)} "
              f"idx={tuple(indices.shape)} cu={tuple(cu_seqlens.shape)} "
              f"max_seqlen_k={max_seqlen_k} total_q={total_q} cfg={(block_n, warps, stages)} "
              f"q_stride={q.stride()} k_stride={k.stride()} idx_stride={indices.stride()} "
              f"q_dtype={q.dtype} k_dtype={k.dtype} idx_dtype={indices.dtype}", flush=True)"""
assert s.count(old) == 1, s.count(old)
s2 = s.replace(old, new, 1)
ast.parse(s2)
open(p, "w").write(s2)
print("qsa shape probe installed")
