"""把 fork ForwardFlags._DEFAULTS 里 0.5.16 缺失的 flag 全部合并进来（默认值取 fork）。"""
import re
import ast

SRC = "/home/mccuseradmin/s5000/sglang-qsa/python/sglang/srt/runtime_context.py"
DST = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/runtime_context.py"


def defaults_block(text):
    i = text.index("_DEFAULTS = {")
    # 括号配平找到块结束
    depth = 0
    for j in range(i + len("_DEFAULTS = "), len(text)):
        ch = text[j]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[i + len("_DEFAULTS = "): j + 1]
    raise RuntimeError("unbalanced")


src_txt = open(SRC).read()
dst_txt = open(DST).read()
src_blk = defaults_block(src_txt)
dst_blk = defaults_block(dst_txt)

src_keys = dict(
    (m.group(1), m.group(2).strip())
    for m in re.finditer(r'^\s*"([\w_]+)":\s*(.+?),\s*$', src_blk, re.M)
)
dst_keys = set(re.findall(r'^\s*"([\w_]+)":', dst_blk, re.M))
missing = {k: v for k, v in src_keys.items() if k not in dst_keys}
if not missing:
    print("no missing flags")
    raise SystemExit(0)
# 只挑能安全求值的默认值（字面量）
safe = {}
for k, v in missing.items():
    try:
        ast.literal_eval(v)
        safe[k] = v
    except Exception:
        safe[k] = "None"
add = "".join(f'        "{k}": {v},\n' for k, v in safe.items())
new_blk = dst_blk.replace("{\n", "{\n" + "        # QFNMX: 从 fork 合并的 flags\n" + add, 1)
dst_txt = dst_txt.replace(dst_blk, new_blk, 1)
open(DST, "w").write(dst_txt)
ast.parse(dst_txt)
print("merged flags:", sorted(safe))
