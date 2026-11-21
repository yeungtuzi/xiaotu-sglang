"""给 fork 的 vision.py 补 MUSA 版 flash_attn_func（varlen -> SDPA 循环实现）。"""
import shutil

F = "/home/mccuseradmin/s5000/sglang-qsa/python/sglang/srt/layers/attention/vision.py"
s = open(F).read()
if "MUSA 回退: flash_attn_func" in s:
    print("already patched")
    raise SystemExit

anchor = "        return flash_attn_varlen_func(*args, **kwargs)\n"
assert s.count(anchor) == 1, s.count(anchor)

fallback = anchor + '''
elif _is_musa:
    # MUSA 回退: flash_attn_func 用 SDPA 逐序列实现（纯文本负载下只在图捕获
    # 的 dummy 前向中生效；视觉真正使用时会慢，但语义正确）。
    def flash_attn_func(  # noqa: F811
        q,
        k,
        v,
        cu_seqlens_q=None,
        cu_seqlens_k=None,
        max_seqlen_q=None,
        max_seqlen_k=None,
        softmax_scale=None,
        window_size=None,
        sinks=None,
        **kwargs,
    ):
        import torch as _t
        import torch.nn.functional as _F

        if cu_seqlens_q is None:
            cu_q = [0, q.shape[0]]
        else:
            cu_q = [int(x) for x in cu_seqlens_q.tolist()]
        if cu_seqlens_k is None:
            cu_k = [0, k.shape[0]]
        else:
            cu_k = [int(x) for x in cu_seqlens_k.tolist()]
        outs = []
        for i in range(len(cu_q) - 1):
            qs, qe = cu_q[i], cu_q[i + 1]
            ks, ke = cu_k[i], cu_k[i + 1]
            if qe <= qs:
                continue
            qq = q[qs:qe].transpose(0, 1).unsqueeze(0)
            kk = k[ks:ke].transpose(0, 1).unsqueeze(0)
            vv = v[ks:ke].transpose(0, 1).unsqueeze(0)
            o = _F.scaled_dot_product_attention(
                qq, kk, vv, scale=softmax_scale, is_causal=False
            )
            outs.append(o.squeeze(0).transpose(0, 1).contiguous())
        if not outs:
            return _t.zeros_like(q)
        return _t.cat(outs, dim=0)
'''

shutil.copy(F, F + ".bak_qfn")
s = s.replace(anchor, fallback, 1)
open(F, "w").write(s)
import ast
ast.parse(open(F).read())
print("vision musa fallback patched")
