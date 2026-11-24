import ast, shutil
p = "/h/sglang-qsa/python/sglang/kernels/ops/attention/dsv4/norm_rope.py"
s = open(p).read()
if "QFNMX_MUSA_MLA" in s:
    print("already"); raise SystemExit

# 1) fused_norm_rope_inplace
old1 = """    freq_cis = torch.view_as_real(freq_cis).flatten(-2)
    module = _jit_fused_norm_rope_module(kv.dtype, kv.shape[-1], freq_cis.shape[-1])"""
new1 = """    if os.environ.get("QFNMX_MUSA_MLA") == "1":  # QFNMX_MUSA_MLA
        from sglang.kernels.ops.attention.dsv4.qfnmx_musa_ops import (
            fused_norm_rope_inplace_triton_musa,
        )

        fused_norm_rope_inplace_triton_musa(kv, weight, float(eps), freq_cis, positions)
        return
    freq_cis = torch.view_as_real(freq_cis).flatten(-2)
    module = _jit_fused_norm_rope_module(kv.dtype, kv.shape[-1], freq_cis.shape[-1])"""
assert old1 in s, "anchor1"
s = s.replace(old1, new1, 1)

# 2) fused_q_norm_rope 的 JIT 分支
old2 = """    else:
        module = _jit_main_q_norm_rope_module(
            q_input.dtype, head_dim, rope_dim, eps is not None
        )
        module.forward(q_input, q_output, freqs_real, positions, eps or 0.0)"""
new2 = """    elif os.environ.get("QFNMX_MUSA_MLA") == "1":  # QFNMX_MUSA_MLA
        from sglang.kernels.ops.attention.dsv4.qfnmx_musa_ops import (
            fused_q_norm_rope_triton,
        )

        fused_q_norm_rope_triton(q_input, q_output, eps, freqs_cis, positions)
    else:
        module = _jit_main_q_norm_rope_module(
            q_input.dtype, head_dim, rope_dim, eps is not None
        )
        module.forward(q_input, q_output, freqs_real, positions, eps or 0.0)"""
assert old2 in s, "anchor2"
s = s.replace(old2, new2, 1)

if "\nimport os" not in s:
    s = s.replace("from __future__ import annotations", "from __future__ import annotations\nimport os", 1)

shutil.copy(p, p + ".bak_qfnmx_normrope")
ast.parse(s)
open(p, "w").write(s)
print("patched norm_rope MUSA dispatch")
