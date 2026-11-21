"""QFNMX_FE_MID 的 dump 里补上 sorted_token_ids / expert_ids / num_post。"""
p = ("/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/moe/"
     "moe_runner/triton_utils/fused_moe.py")
s = open(p).read()
if "QFNMX_MID_SORT" in s:
    print("already"); raise SystemExit(0)
old = '''                        "cache1": intermediate_cache1[
                            : num_tokens * topk
                        ].detach().float().cpu(),
                        "num_tokens": int(num_tokens),
                        "topk": int(topk),
                    },'''
assert s.count(old) == 1, s.count(old)
new = '''                        "cache1": intermediate_cache1[
                            : num_tokens * topk
                        ].detach().float().cpu(),
                        "num_tokens": int(num_tokens),
                        "topk": int(topk),
                        # QFNMX_MID_SORT: cache1 的行序由 sorted_token_ids 决定，
                        # 必须一起存下来才能反查每一行属于哪个 (token, topk) 槽。
                        "sorted_token_ids": sorted_token_ids.detach().cpu(),
                        "expert_ids": expert_ids.detach().cpu(),
                        "num_post": int(num_tokens_post_padded.item()),
                    },'''
s = s.replace(old, new, 1)
import ast
ast.parse(s)
open(p + ".midsort_bak", "w").write(open(p).read())
open(p, "w").write(s)
print("mid-sort dump installed")
