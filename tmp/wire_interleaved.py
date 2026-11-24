import ast
p = "/h/sglang-qsa/python/sglang/kernels/ops/attention/dsv4/qfnmx_musa_ops.py"
s = open(p).read()
if "accumulate_interleaved_decode" in s:
    print("already"); raise SystemExit
s = s.replace("""    from vllm.v1.attention.backends.mla.sparse_mla_kernels import (
        accumulate_fp8ds_global_slots_sparse_mla_attention_chunk_multihead as _acc,
        finish_sparse_mla_attention_with_sink as _finish,
    )""",
"""    from vllm.v1.attention.backends.mla.sparse_mla_kernels import (
        finish_sparse_mla_attention_with_sink as _finish,
    )
    from sglang.kernels.ops.attention.dsv4.qfnmx_interleaved_mla import (
        accumulate_interleaved_decode as _acc,
    )""")
s = s.replace("_acc(q, k_cache, slots, lens, _PAGE_SIZE, float(softmax_scale), max_score, denom, acc, 0, 2)",
              "_acc(q, k_cache, slots, lens, _PAGE_SIZE, float(softmax_scale), max_score, denom, acc, 0, 2)")
s = s.replace("_acc(q, extra_k_cache, e_slots, e_lens, _PAGE_SIZE, float(softmax_scale), max_score, denom, acc, 0, 2)",
              "_acc(q, extra_k_cache, e_slots, e_lens, _PAGE_SIZE, float(softmax_scale), max_score, denom, acc, 0, 2)")
ast.parse(s)
open(p, "w").write(s)
print("wired interleaved kernel")
