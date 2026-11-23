import ast, shutil, os
p = "/h/sglang-qsa/python/sglang/srt/function_call/kimik3_structural_tag.py"
if not os.path.exists(p):
    print("missing file"); raise SystemExit
src = open(p).read()
if "QFNMX_OPT_KIMI" in src:
    print("already"); raise SystemExit
lines = src.split("\n")
out = []
patched = False
for i, l in enumerate(lines):
    if l.startswith("from xgrammar.structural_tag import") and not patched:
        out.append("try:  # QFNMX_OPT_KIMI: 新版 xgrammar 才有 AnyTokensFormat")
        j = i
        while j < len(lines) and (lines[j].startswith(" ") or lines[j].rstrip().endswith(",") or lines[j].startswith("from ") or lines[j].startswith(")")):
            out.append("    " + lines[j]); j += 1
        out.append("except Exception:  # 退化为不可用")
        out.append("    AnyTokensFormat = None")
        patched = True
        # 跳过原块
        globals()['skip'] = j
        src_lines = lines
        break
    out.append(l)
if not patched:
    print("anchor not found"); raise SystemExit
rest = src_lines[globals()['skip']:]
new_src = "\n".join(out + rest)
shutil.copy(p, p + ".bak_qfnmx_kimi")
open(p, "w").write(new_src)
ast.parse(new_src)
print("patched kimi optional")
