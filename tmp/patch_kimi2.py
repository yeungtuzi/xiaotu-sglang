import ast, shutil, os
# 1) 还原被改坏的 structural_tag
p2 = "/h/sglang-qsa/python/sglang/srt/function_call/kimik3_structural_tag.py"
if os.path.exists(p2 + ".bak_qfnmx_kimi"):
    shutil.copy(p2 + ".bak_qfnmx_kimi", p2)
    print("restored structural_tag")

# 2) 在 function_call_parser 里把 KimiK3Detector 变成可选
p = "/h/sglang-qsa/python/sglang/srt/function_call/function_call_parser.py"
src = open(p).read()
if "QFNMX_OPT_KIMI" in src:
    print("already patched parser"); raise SystemExit
old = "from sglang.srt.function_call.kimik3_detector import KimiK3Detector"
if old not in src:
    print("anchor missing"); raise SystemExit
new = ("try:  # QFNMX_OPT_KIMI\n"
       "    from sglang.srt.function_call.kimik3_detector import KimiK3Detector\n"
       "except Exception:\n"
       "    KimiK3Detector = None")
shutil.copy(p, p + ".bak_qfnmx_kimi")
out = src.replace(old, new, 1)
ast.parse(out)
open(p, "w").write(out)
print("patched parser optional")
