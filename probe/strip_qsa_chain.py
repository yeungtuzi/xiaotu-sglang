"""剥掉所有 QSA_CHAIN 探针块，恢复文件干净。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/qsa/sparse_attn.py"
lines = open(p).read().splitlines(True)
out = []
i = 0
removed = 0
while i < len(lines):
    if "QSA_CHAIN" in lines[i] and lines[i].strip().startswith("try:"):
        j = i + 1
        while j < len(lines) and lines[j].strip() not in ("pass",):
            j += 1
        i = j + 1
        removed += 1
        continue
    out.append(lines[i])
    i += 1
s = "".join(out)
ast.parse(s)
open(p, "w").write(s)
print("removed blocks:", removed)
