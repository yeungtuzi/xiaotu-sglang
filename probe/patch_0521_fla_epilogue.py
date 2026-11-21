"""0.5.21 FLA：epilogue 的混合条件改为嵌套 constexpr 分支；INPLACE 分支内补 valid_state。"""
import ast
import pathlib
import shutil

F = pathlib.Path("/home/mccuseradmin/s5000/sgl-0521/sglang/kernels/ops/attention/fla/chunk_delta_h.py")
s = F.read_text()
if "if INPLACE_UPDATE:\n        if valid_state:" in s:
    print("already")
    raise SystemExit

# 1) INPLACE_UPDATE 分支补 valid_state
old = """        index_u = tl.load(initial_state_indices + i_n).to(tl.int64)
        ht = initial_state + index_u * stride_init_state
        ht = ht + i_h * V * K
"""
assert s.count(old) == 1
s = s.replace(old, old + "        valid_state = index_u >= 0\n", 1)

# 2) epilogue: 混合条件 -> 嵌套，整体缩进 +4
start = s.index("    # epilogue\n    if INPLACE_UPDATE and valid_state:")
body_start = s.index("\n", s.index("if INPLACE_UPDATE and valid_state:")) + 1
# 找到块结束：下一个缩进 <= 4 且非空的行
lines = s[body_start:].split("\n")
end_rel = 0
for i, l in enumerate(lines):
    if l.strip() and not l.startswith("        "):
        end_rel = i
        break
block = "\n".join(lines[:end_rel])
new_block = "\n".join(("    " + l) if l.strip() else l for l in block.split("\n"))
s = (
    s[: s.index("    if INPLACE_UPDATE and valid_state:")]
    + "    if INPLACE_UPDATE:\n        if valid_state:\n"
    + new_block
    + "\n"
    + "\n".join(lines[end_rel:])
)

shutil.copy(F, str(F) + ".bak_qfn_fla6")
F.write_text(s)
ast.parse(s)
print("epilogue guarded")
