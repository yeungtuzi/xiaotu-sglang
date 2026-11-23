import ast, shutil, os
targets = [
 "/h/sglang-qsa/python/sglang/srt/entrypoints/openai/serving_chat.py",
]
old = "from sglang.srt.function_call.kimik3_detector import KimiK3Detector"
new = ("try:  # QFNMX_OPT_KIMI\n"
       "    from sglang.srt.function_call.kimik3_detector import KimiK3Detector\n"
       "except Exception:\n"
       "    KimiK3Detector = None")
for p in targets:
    src = open(p).read()
    if "QFNMX_OPT_KIMI" in src:
        print("already", p); continue
    if old not in src:
        print("anchor missing", p); continue
    shutil.copy(p, p + ".bak_qfnmx_kimi")
    out = src.replace(old, new, 1)
    ast.parse(out)
    open(p, "w").write(out)
    print("patched", p)
