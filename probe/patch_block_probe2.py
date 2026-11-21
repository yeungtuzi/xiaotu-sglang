"""QSA indexer 块探针（保留原缩进）。"""
import ast
import re

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/qsa/qsa_indexer.py"
lines = open(p).read().splitlines(True)
if any("QFNMX_BLOCK_PROBE" in ln for ln in lines):
    print("already"); raise SystemExit(0)
out = []
done = False
for ln in lines:
    m = re.match(r"(\s*)block_indices = qsa_fast_topk\(", ln)
    if m and not done:
        done = True
        ind = m.group(1)
        out.append(f"{ind}try:  # QFNMX_BLOCK_PROBE\n")
        out.append(f"{ind}    import os as _obp\n")
        out.append(f"{ind}    if _obp.environ.get('QFNMX_BLOCK_PROBE') == '1' and not globals().get('_bp_done'):\n")
        out.append(f"{ind}        globals()['_bp_done'] = True\n")
        out.append(f"{ind}        print(f'[BLOCK_PROBE] logits={{tuple(logits.shape)}} starts={{row_starts[:4].tolist()}} ends={{row_ends[:4].tolist()}}', flush=True)\n")
        out.append(f"{ind}except Exception as _eb:\n")
        out.append(f"{ind}    print(f'[BLOCK_PROBE] fail {{_eb}}', flush=True)\n")
    out.append(ln)
s = "".join(out)
ast.parse(s)
open(p, "w").write(s)
print("block probe installed" if done else "anchor missing")
