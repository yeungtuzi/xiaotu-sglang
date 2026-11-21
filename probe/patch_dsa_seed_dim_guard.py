"""非 DeepSeek-DSA 模型（如 qwen4 的 QSA）不参与 PD seed 维度计算 -> 返回 0。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/disaggregation/utils.py"
s = open(p).read()
if "QFNMX dsa guard" in s:
    print("already")
    raise SystemExit(0)
old = """    if not getattr(hf_config, "index_share_for_mtp_iteration", False):
        return 0
    return get_dsa_index_topk(hf_config)"""
new = """    if not getattr(hf_config, "index_share_for_mtp_iteration", False):
        return 0
    # QFNMX dsa guard: qwen4 的 QSA 也带 index_share 字段，但不是 DeepSeek DSA
    try:
        from sglang.srt.configs.model_config import is_deepseek_dsa

        if not is_deepseek_dsa(hf_config):
            return 0
    except Exception:
        return 0
    return get_dsa_index_topk(hf_config)"""
assert old in s, "anchor"
s = s.replace(old, new, 1)
open(p, "w").write(s)
ast.parse(s)
print("dsa seed dim guard added")
