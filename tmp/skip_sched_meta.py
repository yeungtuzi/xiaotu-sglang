import ast
p = "/h/sglang-qsa/python/sglang/srt/layers/attention/deepseek_v4_backend.py"
s = open(p).read()
old = """                if self.is_dsv41 and (
                    not self._swa_interleaved
                    or _flashmla_v41_splits_kv("""
new = """                if os.environ.get("QFNMX_MUSA_MLA") != "1" and self.is_dsv41 and (  # QFNMX_MUSA_MLA
                    not self._swa_interleaved
                    or _flashmla_v41_splits_kv("""
assert old in s, "anchor"
s = s.replace(old, new, 1)
ast.parse(s)
open(p, "w").write(s)
print("skipped flashmla sched meta on MUSA")
