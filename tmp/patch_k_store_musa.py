import ast, shutil

# ---- 1) qfnmx_musa_ops 增加 K 的 norm+rope+store ----
p1 = "/h/sglang-qsa/python/sglang/kernels/ops/attention/dsv4/qfnmx_musa_ops.py"
s = open(p1).read()
if "fused_k_norm_rope_store_musa" in s:
    print("ops already patched")
else:
    s += '''

def fused_k_norm_rope_store_musa(
    kv: torch.Tensor,
    kv_weight: torch.Tensor,
    eps: float,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    out_loc: torch.Tensor,
    kvcache: torch.Tensor,
    page_size: int,
    layout,
    q=None,
) -> None:
    """等价于 JIT 的 `fused_k_norm_rope_flashmla`（V4 布局）：
    **带 weight** 的 RMSNorm + 末 64 维 RoPE + 写入分页 cache。

    JIT 源码 `main_norm_rope.cuh` 的 K 内核会 `weight_vec.load(params.kv_weight, ...)` 并乘上，
    所以这里不能像 Q 侧那样省掉 weight。
    """
    from sglang.kernels.ops.attention.dsv4.rope import apply_rotary_emb_triton
    from sglang.kernels.ops.kvcache.triton_store_cache import (
        triton_fused_store_flashmla,
    )

    assert q is None, "MUSA path does not fuse query rope into the K store"
    v = kv.to(torch.float32)
    var = v.pow(2).mean(dim=-1, keepdim=True)
    normed = (v * torch.rsqrt(var + float(eps))).to(kv.dtype)
    normed = normed * kv_weight.to(normed.dtype)

    rope_dim = 2 * freqs_cis.shape[-1]
    apply_rotary_emb_triton(normed[..., -rope_dim:], freqs_cis, positions=positions)
    triton_fused_store_flashmla(normed, kvcache, out_loc, page_size)
'''
    open(p1, "w").write(s)
    print("ops patched (K store)")

# ---- 2) norm_rope.fused_k_norm_rope_flashmla 派发 ----
p2 = "/h/sglang-qsa/python/sglang/kernels/ops/attention/dsv4/norm_rope.py"
s2 = open(p2).read()
if "QFNMX_MUSA_MLA" in s2 and "fused_k_norm_rope_store_musa" in s2:
    print("norm_rope already patched")
else:
    old = """    layout = KVLayout.parse(layout)
    freqs_real = torch.view_as_real(freqs_cis).flatten(-2)
    head_dim = kv.shape[-1]"""
    new = """    layout = KVLayout.parse(layout)
    if os.environ.get("QFNMX_MUSA_MLA") == "1":  # QFNMX_MUSA_MLA
        from sglang.kernels.ops.attention.dsv4.qfnmx_musa_ops import (
            fused_k_norm_rope_store_musa,
        )

        fused_k_norm_rope_store_musa(
            kv, kv_weight, float(eps), freqs_cis, positions, out_loc, kvcache, page_size, layout, q
        )
        return
    freqs_real = torch.view_as_real(freqs_cis).flatten(-2)
    head_dim = kv.shape[-1]"""
    assert old in s2, "norm_rope anchor"
    s2 = s2.replace(old, new, 1)
    open(p2, "w").write(s2)
    print("norm_rope patched (K store dispatch)")

# ---- 3) attn.fused_store_cache 走 Triton（V4） ----
p3 = "/h/sglang-qsa/python/sglang/kernels/ops/attention/dsv4/attn.py"
s3 = open(p3).read()
if "QFNMX_MUSA_MLA" in s3:
    print("attn already patched")
else:
    old3 = """    if is_hip_runtime() and layout is KVLayout.V4:"""
    new3 = """    if (is_hip_runtime() or __import__("os").environ.get("QFNMX_MUSA_MLA") == "1") and layout is KVLayout.V4:"""
    assert old3 in s3, "attn anchor"
    s3 = s3.replace(old3, new3, 1)
    open(p3, "w").write(s3)
    print("attn patched (store dispatch)")

for p in (p1, p2, p3):
    ast.parse(open(p).read())
print("all syntax ok")
