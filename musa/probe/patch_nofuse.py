"""强制关闭 shared expert 融合，用于因果性验证。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(p).read()
if "QFNMX_NOFUSE" in s:
    print("already"); raise SystemExit(0)
old = """    @staticmethod
    def shared_experts_fusion_disable_reason(hf_config, quant_config):
        return Qwen4ExpVLModel.shared_experts_fusion_disable_reason(
            hf_config, quant_config
        )"""
new = """    @staticmethod
    def shared_experts_fusion_disable_reason(hf_config, quant_config):
        return "QFNMX_NOFUSE: 因果性验证，强制关闭 shared expert 融合"  # QFNMX_NOFUSE"""
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new, 1)
ast.parse(s)
open(p + ".nofuse_bak", "w").write(open(p).read())
open(p, "w").write(s)
print("nofuse installed")
