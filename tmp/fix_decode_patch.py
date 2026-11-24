import ast
p = "/h/sglang-qsa/python/sglang/srt/layers/attention/deepseek_v4_backend.py"
s = open(p).read()
broken = '''                    if os.environ.get("QFNMX_MUSA_MLA") == "1":  # QFNMX_MUSA_MLA
                    from sglang.kernels.ops.attention.dsv4.qfnmx_musa_ops import (
                        flash_mla_with_kvcache_musa as flash_mla_with_kvcache,
                    )
                else:
                    flash_mla_with_kvcache = self._flash_mla_with_kvcache'''
fixed = '''                    if os.environ.get("QFNMX_MUSA_MLA") == "1":  # QFNMX_MUSA_MLA
                        from sglang.kernels.ops.attention.dsv4.qfnmx_musa_ops import (
                            flash_mla_with_kvcache_musa as flash_mla_with_kvcache,
                        )
                    else:
                        flash_mla_with_kvcache = self._flash_mla_with_kvcache'''
assert broken in s, "broken anchor not found"
s = s.replace(broken, fixed, 1)
ast.parse(s)
open(p, "w").write(s)
print("fixed decode dispatch indentation")
