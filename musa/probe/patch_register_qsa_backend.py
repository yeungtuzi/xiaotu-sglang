"""把 QSA 稀疏注意力后端接进 MUSA 的 attention registry（纯新增）。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/attention_registry.py"
s = open(p).read()
if 'register_attention_backend("qsa")' in s:
    print("already")
    raise SystemExit(0)

# 1) 注册 qsa 后端（放在 dsa 注册之后）
old_reg = '@register_attention_backend("dsa")'
i = s.index(old_reg)
j = s.index("\n\n\n", i)
reg = '''

@register_attention_backend("qsa")
def create_qsa_backend(runner):
    # QFNMX: Qwen QSA 稀疏注意力后端（自上游回移）
    from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
        QwenSparseAttnBackend,
    )

    return QwenSparseAttnBackend(runner)'''
s = s[:j] + reg + s[j:]

# 2) hybrid GDN 分支里替换 full_attn_backend
old_h = "            logger.info(f\"Using hybrid linear attention backend for hybrid GDN models.\")\n            linear_attn_backend = GDNAttnBackend(runner)"
new_h = """            logger.info(f"Using hybrid linear attention backend for hybrid GDN models.")
            linear_attn_backend = GDNAttnBackend(runner)
            # QFNMX: qwen4 的 full-attention 层跑 QSA 稀疏注意力
            from sglang.srt.layers.attention.qsa.config import is_qwen_qsa

            if is_qwen_qsa(runner.model_config.hf_config):
                from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
                    QwenSparseAttnBackend,
                )

                logger.info("Using QSA for sparse full-attention layers.")
                full_attn_backend = QwenSparseAttnBackend(runner)"""
assert old_h in s, "hybrid anchor"
s = s.replace(old_h, new_h, 1)
open(p, "w").write(s)
ast.parse(s)
print("qsa backend registered + hybrid wiring")
