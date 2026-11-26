import shutil, sys
P = "/h/sglang-qsa/python/sglang/kernels/ops/attention/dsv4/qfnmx_musa_ops.py"
s = open(P).read()
if "QFNMX_QFUSED" in s:
    print("already patched"); sys.exit(0)
shutil.copy2(P, P + ".bak_qfused_j236")
anchor = '''    """等价于 JIT 的 `fused_q_norm_rope`：可选 RMSNorm + 末 rope_dim 维 RoPE，写入 q_output。"""
    from sglang.kernels.ops.attention.dsv4.rope import apply_rotary_emb_triton
'''
assert anchor in s
new = anchor + '''    if __import__("os").environ.get("QFNMX_QFUSED", "0") == "1" and q_input.dim() == 3:
        # J236：1 个 Triton kernel 完成 norm+rope+写 q_out（原路径 ~8 次 launch）
        from sglang.kernels.ops.attention.dsv4.qfnmx_q_fused import q_norm_rope_fused

        q_norm_rope_fused(q_input, q_output, eps, freqs_cis, positions, q_input.shape[-2])
        return
'''
s = s.replace(anchor, new, 1)
open(P, "w").write(s)
print("patched qfused")
