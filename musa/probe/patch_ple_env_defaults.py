"""HybridReqToTokenPool 从环境变量兜底取 PLE 配置（不依赖具体构造点）。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/mem_cache/memory_pool.py"
s = open(P).read()
if "QFNMX_PLE_ENV" in s:
    print("already")
    raise SystemExit(0)
old = """        self.ngram_pool = None
        self.ple_ngram_size = ple_ngram_size"""
new = """        self.ngram_pool = None
        # QFNMX_PLE_ENV: 构造点可能不传 PLE 参数，这里用环境变量兜底
        import os as _os_penv

        if ple_ngram_size is None:
            _env_n = int(_os_penv.environ.get("QFNMX_PLE_NGRAM", "0") or 0)
            ple_ngram_size = _env_n or None
        if ple_ngram_eos_token_id is None:
            ple_ngram_eos_token_id = int(
                _os_penv.environ.get("QFNMX_PLE_EOS", "0") or 0
            )
        self.ple_ngram_size = ple_ngram_size"""
assert old in s, "anchor"
s = s.replace(old, new, 1)
open(P, "w").write(s)
ast.parse(s)
print("env defaults installed")
