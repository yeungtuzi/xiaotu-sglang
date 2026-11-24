import ast, shutil

# ---------- 1) qfnmx_musa_ops：加解码版 flash_mla_with_kvcache ----------
p1 = "/h/sglang-qsa/python/sglang/kernels/ops/attention/dsv4/qfnmx_musa_ops.py"
s = open(p1).read()
if "flash_mla_with_kvcache_musa" not in s:
    s += '''

def flash_mla_with_kvcache_musa(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    head_dim_v: int,
    block_table=None,
    cache_seqlens=None,
    tile_scheduler_metadata=None,
    softmax_scale: float = 1.0,
    is_fp8_kvcache: bool = True,
    indices=None,
    topk_length=None,
    attn_sink=None,
    extra_k_cache=None,
    extra_indices_in_kvcache=None,
    extra_topk_length=None,
    **_ignored,
):
    """用 vLLM 的可移植 Triton 稀疏 MLA 解码内核替换 FlashMLA 的 decode 调用。

    V4 布局（448B fp8 + 64×bf16 + 8B e8m0）与内核假设完全一致；
    主 cache 与 extra cache 两段各自累加进同一个在线 softmax 状态，最后按 sink 收尾。
    """
    import sys as _sys

    _sys.path.insert(0, "/h/shim")
    from vllm.v1.attention.backends.mla.sparse_mla_kernels import (
        accumulate_fp8ds_global_slots_sparse_mla_attention_chunk_multihead as _acc,
        finish_sparse_mla_attention_with_sink as _finish,
    )

    if q.dim() == 4:
        assert q.shape[1] == 1
        q = q[:, 0]
    T, H, D = q.shape
    assert D == 512, f"expect 512 q dim, got {D}"

    max_score = torch.full((T, H), float("-inf"), dtype=torch.float32, device=q.device)
    denom = torch.zeros((T, H), dtype=torch.float32, device=q.device)
    acc = torch.zeros((T, H, D), dtype=torch.float32, device=q.device)

    def _slots(idx):
        if idx.dim() == 3:
            assert idx.shape[1] == 1
            idx = idx[:, 0]
        return idx.to(torch.int32)

    block_size = 1
    # block_size 由 cache 布局决定：k_cache 形状 [num_blocks, block_stride]，每 block 含 page_size 个 token
    page_size = getattr(k_cache, "shape", [0, 0])[0] and 1 or 1

    slots = _slots(indices)
    lens = topk_length.to(torch.int32) if topk_length is not None else torch.full(
        (T,), slots.shape[1], dtype=torch.int32, device=q.device
    )
    _acc(q, k_cache, slots, lens, _PAGE_SIZE, float(softmax_scale), max_score, denom, acc, 0, 2)

    if extra_k_cache is not None and extra_indices_in_kvcache is not None:
        e_slots = _slots(extra_indices_in_kvcache)
        e_lens = (
            extra_topk_length.to(torch.int32)
            if extra_topk_length is not None
            else torch.full((T,), e_slots.shape[1], dtype=torch.int32, device=q.device)
        )
        _acc(q, extra_k_cache, e_slots, e_lens, _PAGE_SIZE, float(softmax_scale), max_score, denom, acc, 0, 2)

    out = torch.empty((T, H, head_dim_v), dtype=q.dtype, device=q.device)
    if attn_sink is not None:
        _finish(max_score, denom, acc, attn_sink, out)
    else:
        out.copy_((acc / denom.unsqueeze(-1).clamp_min(1e-30))[..., :head_dim_v].to(q.dtype))
    return (out.unsqueeze(1), None, None)
'''
    open(p1, "w").write(s)
    print("ops patched (decode mla)")

# ---------- 2) backend：decode 分支派发 ----------
p2 = "/h/sglang-qsa/python/sglang/srt/layers/attention/deepseek_v4_backend.py"
s2 = open(p2).read()
if "flash_mla_with_kvcache_musa" in s2:
    print("backend already patched")
else:
    old = """                flash_mla_with_kvcache = self._flash_mla_with_kvcache"""
    new = """                if os.environ.get("QFNMX_MUSA_MLA") == "1":  # QFNMX_MUSA_MLA
                    from sglang.kernels.ops.attention.dsv4.qfnmx_musa_ops import (
                        flash_mla_with_kvcache_musa as flash_mla_with_kvcache,
                    )
                else:
                    flash_mla_with_kvcache = self._flash_mla_with_kvcache"""
    assert old in s2, "backend anchor"
    s2 = s2.replace(old, new, 1)
    open(p2, "w").write(s2)
    print("backend patched")

for p in (p1, p2):
    ast.parse(open(p).read())
print("syntax ok")
