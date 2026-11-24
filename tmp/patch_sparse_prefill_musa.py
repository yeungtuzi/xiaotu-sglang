import ast

# 1) ops：加 flash_mla_sparse_fwd 的 MUSA 版
p1 = "/h/sglang-qsa/python/sglang/kernels/ops/attention/dsv4/qfnmx_musa_ops.py"
s = open(p1).read()
if "flash_mla_sparse_fwd_musa" not in s:
    s += '''

def flash_mla_sparse_fwd_musa(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    d_v: int,
    attn_sink: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
):
    """用 vLLM 的可移植 Triton 稀疏 MLA 内核替换 FlashMLA 的 prefill 调用。

    契约与 `flash_mla_interface.flash_mla_sparse_fwd` 一致：
      q: [T, H, D]（或 [T, 1, H, D]）；kv: [N, ...] 摊平成 [N, D]；indices: [T, 1, C] 或 [T, C]
      topk_length: [T]；返回 (o, max_logits, lse)，后两者这里给 None。
    """
    sys.path.insert(0, "/h/shim")
    from vllm.v1.attention.backends.mla.sparse_mla_kernels import (
        accumulate_indexed_sparse_mla_attention_chunk,
        finish_sparse_mla_attention_with_sink,
    )

    if q.dim() == 4:
        assert q.shape[1] == 1
        q = q[:, 0]
    kv_flat = kv.reshape(-1, kv.shape[-1])
    idx = indices[:, 0] if indices.dim() == 3 else indices
    T, H, D = q.shape
    assert kv_flat.shape[-1] == D, f"kv dim {kv_flat.shape[-1]} != q dim {D}"

    max_score = torch.full((T, H), float("-inf"), dtype=torch.float32, device=q.device)
    denom = torch.zeros((T, H), dtype=torch.float32, device=q.device)
    acc = torch.zeros((T, H, D), dtype=torch.float32, device=q.device)

    accumulate_indexed_sparse_mla_attention_chunk(
        q, kv_flat, idx.to(torch.int32), topk_length.to(torch.int32),
        float(sm_scale), max_score, denom, acc, 0,
    )

    out = torch.empty((T, H, d_v), dtype=q.dtype, device=q.device)
    if attn_sink is not None:
        finish_sparse_mla_attention_with_sink(max_score, denom, acc, attn_sink, out)
    else:
        res = acc / denom.unsqueeze(-1).clamp_min(1e-30)
        out.copy_(res[..., :d_v].to(q.dtype))
    return out, None, None
'''
    open(p1, "w").write(s)
    print("ops patched (sparse prefill)")

# 2) flash_mla_interface：MUSA 时派发到上面的实现
p2 = "/h/sglang-qsa/python/sglang/kernels/ops/attention/flash_mla_interface.py"
s2 = open(p2).read()
if "QFNMX_MUSA_MLA" in s2:
    print("interface already patched")
else:
    old = """def flash_mla_sparse_fwd("""
    new = """def flash_mla_sparse_fwd(
    *args, **kwargs
):
    import os

    if os.environ.get("QFNMX_MUSA_MLA") == "1":  # QFNMX_MUSA_MLA
        from sglang.kernels.ops.attention.dsv4.qfnmx_musa_ops import (
            flash_mla_sparse_fwd_musa,
        )

        return flash_mla_sparse_fwd_musa(*args, **kwargs)
    return _flash_mla_sparse_fwd_orig(*args, **kwargs)


def _flash_mla_sparse_fwd_orig("""
    assert old in s2, "interface anchor"
    s2 = s2.replace(old, new, 1)
    open(p2, "w").write(s2)
    print("interface patched")

for p in (p1, p2):
    ast.parse(open(p).read())
print("syntax ok")
