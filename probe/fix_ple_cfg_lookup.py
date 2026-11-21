"""修正 PLE 配置读取：hf_config 或 text_config 上取 ngram_size / eos_token_id。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/mem_cache/kv_cache_configurator.py"
s = open(P).read()
if "_qfnmx_hf_get" in s:
    print("already")
    raise SystemExit(0)
old = """            ple_ngram_size=getattr(
                self.model_config.hf_config, "ngram_size", None
            ),
            ple_ngram_eos_token_id=getattr(
                self.model_config.hf_config, "eos_token_id", None
            ),"""
new = """            ple_ngram_size=_qfnmx_hf_get(self.model_config, "ngram_size"),
            ple_ngram_eos_token_id=_qfnmx_hf_get(self.model_config, "eos_token_id"),"""
assert old in s, "kwargs anchor"
s = s.replace(old, new, 1)

helper = '''def _qfnmx_hf_get(model_config, name, default=None):
    """从 hf_config 或 text_config 上取字段（Qwen4 的 PLE 参数在 text_config）。"""
    hf = getattr(model_config, "hf_config", None)
    for obj in (hf, getattr(hf, "text_config", None)):
        if obj is not None:
            val = getattr(obj, name, None)
            if val is not None:
                return val
    return default


'''
i = s.index("class ")
s = s[:i] + helper + s[i:]
open(P, "w").write(s)
ast.parse(s)
print("cfg lookup helper added")
