"""打印 QSA indexer 的 logits 统计（一次），缩进自适应。"""
import ast
import re

FORK = "/home/mccuseradmin/s5000/sglang-qsa/python/sglang/srt/layers/attention/qsa/qsa_indexer.py"
DST = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/attention/qsa/qsa_indexer.py"

try:
    ast.parse(open(DST).read())
except SyntaxError:
    import shutil

    shutil.copyfile(FORK, DST)
    print("restored qsa_indexer.py")

s = open(DST).read()
if "QFNMX_DBG_IDX" in s:
    print("already")
    raise SystemExit(0)

lines = s.splitlines()
idx = None
for i, l in enumerate(lines):
    if l.strip().startswith("block_indices = qsa_fast_topk("):
        idx = i
        break
assert idx is not None, "anchor missing"
indent = re.match(r"\s*", lines[idx]).group(0)
block = [
    f"{indent}# QFNMX_DBG_IDX",
    f"{indent}if not globals().get('_qfnmx_dbg_idx'):",
    f"{indent}    globals()['_qfnmx_dbg_idx'] = True",
    f"{indent}    try:",
    f"{indent}        _f = logits.float()",
    f"{indent}        print(",
    f'{indent}            "[QFNMX_DBG_IDX] logits "',
    f'{indent}            f"shape={{tuple(_f.shape)}} mean={{_f.mean().item():.3e}} "',
    f'{indent}            f"absmax={{_f.abs().max().item():.3e}} nan={{int(_f.isnan().sum())}} "',
    f'{indent}            f"starts={{row_starts[:4].tolist()}} ends={{row_ends[:4].tolist()}}",',
    f"{indent}            flush=True,",
    f"{indent}        )",
    f"{indent}    except Exception as e:",
    f'{indent}        print(f"[QFNMX_DBG_IDX] failed: {{e}}", flush=True)',
]
lines[idx:idx] = block
txt = "\n".join(lines) + "\n"
open(DST, "w").write(txt)
ast.parse(txt)
print("indexer debug inserted at line", idx + 1, "indent", repr(indent))
