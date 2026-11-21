"""在 qwen3_5 attention 的 qkv_proj 前后打印统计（layer 0，一次）。"""
import ast
import re

DST = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen3_5.py"
src = open(DST).read()
if "QFNMX_DBG_QKV" in src:
    print("already")
    raise SystemExit(0)
lines = src.splitlines()
hits = [i for i, l in enumerate(lines) if "qkv, _ = self.qkv_proj(hidden_states)" in l]
assert hits, "anchor missing"
i = hits[0]
indent = re.match(r"\s*", lines[i]).group(0)
block = [
    f"{indent}# QFNMX_DBG_QKV",
    f"{indent}if not globals().get('_qfnmx_dbg_qkv'):",
    f"{indent}    globals()['_qfnmx_dbg_qkv'] = True",
    f"{indent}    try:",
    f"{indent}        _h = hidden_states.float()",
    f"{indent}        print('[QFNMX_DBG_QKV] in mean=%.3e absmax=%.3e nan=%d' % (_h.mean().item(), _h.abs().max().item(), int(_h.isnan().sum())), flush=True)",
    f"{indent}    except Exception as e:",
    f"{indent}        print('[QFNMX_DBG_QKV] in failed: %s' % e, flush=True)",
]
lines[i:i] = block
# qkv 之后
j = i + len(block) + 1
indent2 = indent
block2 = [
    f"{indent2}# QFNMX_DBG_QKV2",
    f"{indent2}if not globals().get('_qfnmx_dbg_qkv2'):",
    f"{indent2}    globals()['_qfnmx_dbg_qkv2'] = True",
    f"{indent2}    try:",
    f"{indent2}        _q = qkv.float()",
    f"{indent2}        print('[QFNMX_DBG_QKV] out mean=%.3e absmax=%.3e nan=%d' % (_q.mean().item(), _q.abs().max().item(), int(_q.isnan().sum())), flush=True)",
    f"{indent2}    except Exception as e:",
    f"{indent2}        print('[QFNMX_DBG_QKV] out failed: %s' % e, flush=True)",
]
lines[j:j] = block2
txt = "\n".join(lines) + "\n"
open(DST, "w").write(txt)
ast.parse(txt)
print("qkv probe inserted at", i + 1, "/", j + 1)
