"""把 ple_ngram_size/ple_ngram_eos_token_id 加到 HybridReqToTokenPool.__init__ 签名（之前的补丁改错了类）。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/mem_cache/memory_pool.py"
s = open(P).read()
if "QFNMX_PLE_SIG" in s:
    print("already")
    raise SystemExit(0)
i = s.index("class HybridReqToTokenPool(")
head, tail = s[:i], s[i:]
old = """        enable_gdn_replayssm_spec: bool = False,
    ):"""
new = """        enable_gdn_replayssm_spec: bool = False,
        ple_ngram_size: Optional[int] = None,  # QFNMX_PLE_SIG
        ple_ngram_eos_token_id: Optional[int] = None,
    ):"""
assert old in tail, "sig anchor"
tail = tail.replace(old, new, 1)
s = head + tail
open(P, "w").write(s)
ast.parse(s)
print("HybridReqToTokenPool signature fixed")
