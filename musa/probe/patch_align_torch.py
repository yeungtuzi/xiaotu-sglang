"""把 MUSA 上的 moe_align_block_size 切到 torch 实现（就地填充，接口不变）。"""
import ast

p = ("/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/moe/"
     "moe_runner/triton_utils/moe_align_block_size.py")
s = open(p).read()
if "QFNMX_ALIGN_TORCH" in s:
    print("already"); raise SystemExit(0)

HELPER = '''
def _qfnmx_use_torch_align():
    """QFNMX_ALIGN_TORCH: MUSA 上 AOT align kernel 会越界访存，改走 torch 实现。"""
    import os as _os

    if _os.environ.get("QFNMX_ALIGN_TORCH", "1") != "1":
        return False
    try:
        import torch as _t

        return bool(getattr(_t.version, "musa", None))
    except Exception:
        return False


def _qfnmx_torch_align(
    topk_ids, num_experts, block_size, sorted_ids, expert_ids,
    num_tokens_post_pad, cumsum_buffer,
):
    """按 docstring 语义就地填充（填充哨兵 = num_tokens = T*K）。"""
    import torch as _t

    T, K = topk_ids.shape
    num_tokens = T * K
    flat = topk_ids.reshape(-1).to(_t.int64)
    if flat.numel():
        flat = flat.clamp_(0, max(num_experts - 1, 0))
    counts = _t.bincount(flat, minlength=num_experts)
    padded = ((counts + block_size - 1) // block_size) * block_size
    num_post = int(padded.sum().item())
    sorted_ids.fill_(num_tokens)
    expert_ids.fill_(-1)
    if num_post:
        order = _t.argsort(flat, stable=True)
        starts = _t.cumsum(padded, 0) - padded
        pos = starts[flat[order]] + _t.arange(
            flat.numel(), device=flat.device, dtype=_t.int64
        )
        sorted_ids[pos] = _t.arange(
            flat.numel(), device=flat.device, dtype=sorted_ids.dtype
        )
        blk = padded // block_size
        blk_starts = _t.cumsum(blk, 0) - blk
        for e in range(num_experts):
            nb = int(blk[e])
            if nb:
                b0 = int(blk_starts[e])
                expert_ids[b0:b0 + nb] = e
    num_tokens_post_pad.fill_(num_post)
    if cumsum_buffer is not None:
        cumsum_buffer.zero_()
    return None


'''

anchor = "def moe_align_block_size("
assert s.count(anchor) == 1, s.count(anchor)
s = s.replace(anchor, HELPER + anchor, 1)

old_call = """    else:
        sgl_moe_align_block_size(
            topk_ids,
            num_experts + 1,
            block_size,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
            cumsum_buffer,
            True,
            ignore_invalid_expert,
        )"""
new_call = """    else:
        if _qfnmx_use_torch_align():  # QFNMX_ALIGN_TORCH
            _qfnmx_torch_align(
                topk_ids,
                num_experts + 1,
                block_size,
                sorted_ids,
                expert_ids,
                num_tokens_post_pad,
                cumsum_buffer,
            )
        else:
            sgl_moe_align_block_size(
                topk_ids,
                num_experts + 1,
                block_size,
                sorted_ids,
                expert_ids,
                num_tokens_post_pad,
                cumsum_buffer,
                True,
                ignore_invalid_expert,
            )"""
assert s.count(old_call) == 1, s.count(old_call)
s = s.replace(old_call, new_call, 1)
ast.parse(s)
open(p + ".align_bak", "w").write(open(p).read())
open(p, "w").write(s)
print("align torch patch installed")
