import ast, shutil
p = "/h/sglang-qsa/python/sglang/srt/layers/attention/dsv4/metadata.py"
s = open(p).read()
if "QFNMX_MUSA_MLA" in s:
    print("already"); raise SystemExit
old = """            is_hip() or is_xpu() or envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.get()"""
new = """            is_hip()
            or is_xpu()
            or __import__("os").environ.get("QFNMX_MUSA_MLA") == "1"  # QFNMX_MUSA_MLA
            or envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.get()"""
assert old in s, "anchor"
s = s.replace(old, new, 1)
shutil.copy(p, p + ".bak_qfnmx_metadata")
ast.parse(s)
open(p, "w").write(s)
print("patched metadata deep_gemm skip for MUSA")
