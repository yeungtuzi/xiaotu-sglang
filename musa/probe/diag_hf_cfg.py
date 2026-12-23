"""在 pool 构造处打印 hf_config 的 PLE 字段可见性。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/mem_cache/kv_cache_configurator.py"
s = open(P).read()
if "QFNMX_DIAG_HF" in s:
    print("already")
    raise SystemExit(0)
old = """            ple_ngram_size=_qfnmx_hf_get(self.model_config, "ngram_size"),"""
new = """            ple_ngram_size=_qfnmx_hf_get(self.model_config, "ngram_size"),
            # QFNMX_DIAG_HF"""
assert old in s, "anchor"
s = s.replace(old, new, 1)
# 在 _qfnmx_hf_get 里打印诊断
old2 = '''    hf = getattr(model_config, "hf_config", None)'''
new2 = '''    hf = getattr(model_config, "hf_config", None)
    if not getattr(_qfnmx_hf_get, "_done", False):
        _qfnmx_hf_get._done = True
        tc = getattr(hf, "text_config", None)
        print(
            "[QFNMX_DIAG_HF] hf=%s tc=%s ngram(hf)=%s ngram(tc)=%s keys=%s"
            % (
                type(hf).__name__,
                type(tc).__name__,
                getattr(hf, "ngram_size", "NA"),
                getattr(tc, "ngram_size", "NA"),
                [k for k in dir(hf) if "ngram" in k.lower() or "ple" in k.lower()][:8],
            ),
            flush=True,
        )'''
assert old2 in s, "helper anchor"
s = s.replace(old2, new2, 1)
open(P, "w").write(s)
ast.parse(s)
print("diag added")
