"""0.5.21 FLA：TRACK_STATE 的混合条件改为嵌套 constexpr 分支；无跟踪时 p_track_base 给有效指针。"""
import ast
import pathlib
import shutil

F = pathlib.Path("/home/mccuseradmin/s5000/sgl-0521/sglang/kernels/ops/attention/fla/chunk_delta_h.py")
s = F.read_text()
if "if TRACK_STATE:\n            if i_t == i_track:" in s:
    print("already")
    raise SystemExit

# 1) else 分支给有效指针
old_else = "        i_track = -1\n        p_track_base = track_state\n"
assert s.count(old_else) == 1
s = s.replace(old_else, "        i_track = -1\n        p_track_base = h\n", 1)

# 2) 混合条件 -> 嵌套静态分支（整体缩进 +4）
start = s.index("        if TRACK_STATE and i_t == i_track:")
end = s.index("        p_w = tl.make_block_ptr(", start)
block = s[start:end]
lines = block.rstrip("\n").split("\n")
rest = lines[1:]
new_lines = ["        if TRACK_STATE:", "            if i_t == i_track:"]
for l in rest:
    new_lines.append(("    " + l) if l.strip() else l)
s = s[:start] + "\n".join(new_lines) + "\n\n" + s[end:]

shutil.copy(F, str(F) + ".bak_qfn_fla5")
F.write_text(s)
ast.parse(s)
print("track_state guarded")
