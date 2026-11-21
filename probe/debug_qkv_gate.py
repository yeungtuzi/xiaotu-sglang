"""在 qwen4_exp 的 QSA attention 分支打印 q/k/v/gate 统计（layer 0，一次）。"""
import ast
import re

DST = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
src = open(DST).read()
if "QFNMX_DBG_QKVG" in src:
    print("already")
    raise SystemExit(0)
lines = src.splitlines()
hits = [i for i, l in enumerate(lines) if "_prepare_qkv_gate(" in l and "self._prepare_qkv_gate" in l]
assert hits, "anchor missing"
i = hits[0]
indent = re.match(r"\s*", lines[i]).group(0)
block = [
    f"{indent}# QFNMX_DBG_QKVG",
    f"{indent}if not globals().get('_qfnmx_dbg_qkvg'):",
    f"{indent}    globals()['_qfnmx_dbg_qkvg'] = True",
    f"{indent}    for _nm, _t in (('q', q), ('k', k), ('v', v), ('gate', gate)):",
    f"{indent}        try:",
    f"{indent}            _f = _t.float()",
    f"{indent}            print('[QFNMX_DBG_QKVG] %%s absmax=%%.3e nan=%%d shape=%%s' %% (_nm, _f.abs().max().item(), int(_f.isnan().sum()), tuple(_f.shape)), flush=True)",
    f"{indent}        except Exception as e:",
    f"{indent}            print('[QFNMX_DBG_QKVG] %%s failed %%s' %% (_nm, e), flush=True)",
]
lines[i + 1 : i + 1] = block
txt = "\n".join(lines) + "\n"
open(DST, "w").write(txt)
ast.parse(txt)
print("qkv_gate probe inserted after line", i + 1)
