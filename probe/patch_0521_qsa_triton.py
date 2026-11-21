"""0.5.21：QSA decode 在 MUSA 上走 HIP 的 Triton 路径（sparse_gqa_packed_decode_triton）。"""
import ast
import pathlib
import shutil

F = pathlib.Path(
    "/home/mccuseradmin/s5000/sgl-0521/sglang/srt/layers/attention/qwen_sparse_attn_backend.py"
)
s = F.read_text()
if "is_hip() or is_musa()" in s:
    print("already")
    raise SystemExit

anchor = """        if is_hip():
            relative_indices = torch.arange("""
assert s.count(anchor) == 1, s.count(anchor)
s = s.replace(anchor, """        if is_hip() or is_musa():
            relative_indices = torch.arange(""", 1)

if "import is_musa" not in s:
    lines = s.split("\n")
    idx = next((i for i, l in enumerate(lines) if l.startswith("import torch")), 0)
    lines.insert(idx + 1, "from sglang.srt.utils.common import is_musa")
    s = "\n".join(lines)

shutil.copy(F, str(F) + ".bak_qfn_qsa")
F.write_text(s)
ast.parse(s)
print("qsa triton path enabled for musa")
