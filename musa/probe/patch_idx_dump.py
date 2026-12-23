"""在 QSA prefill 启动处 dump indices。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/qsa/sparse_attn.py"
s = open(p).read()
if "QFNMX_IDX_DUMP" in s:
    print("already"); raise SystemExit(0)
old = '''    _sparse_gqa_prefill[(max_seqlen_k, (cu_seqlens.shape[0] - 1) * num_kv_heads)]('''
new = '''    import os as _oid
    if _oid.environ.get("QFNMX_IDX_DUMP", "0") == "1":
        try:
            globals()["_qfnmx_idx_ctr"] = globals().get("_qfnmx_idx_ctr", 0) + 1
            if globals()["_qfnmx_idx_ctr"] <= 2:
                import torch as _ot
                _ot.save(
                    {"idx": indices.detach().cpu(), "cu": cu_seqlens.detach().cpu(),
                     "topk": int(topk)},
                    "/home/mccuseradmin/s5000/probe/qsa_idx_%d_%d.pt"
                    % (int(cu_seqlens[1] - cu_seqlens[0]), globals()["_qfnmx_idx_ctr"]),
                )
        except Exception as _oe:
            print("[QFNMX_IDX_DUMP] 失败:", _oe, flush=True)
    _sparse_gqa_prefill[(max_seqlen_k, (cu_seqlens.shape[0] - 1) * num_kv_heads)]('''
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new, 1)
ast.parse(s)
open(p, "w").write(s)
print("idx dump installed")
