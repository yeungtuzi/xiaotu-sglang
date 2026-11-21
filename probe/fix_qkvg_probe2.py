"""删除误插入的多行调用中间块，并插到 _prepare_qkv_gate(...) 调用结束之后。"""
import ast
import re

DST = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
lines = open(DST).read().splitlines()

# 1) 删除坏块
start = next(i for i, l in enumerate(lines) if "# QFNMX_DBG_QKVG" in l)
end = next(
    i for i, l in enumerate(lines)
    if i >= start and "] %s failed %s" in l
)
del lines[start : end + 1]
txt = "\n".join(lines) + "\n"
ast.parse(txt)
print("block removed, syntax ok")

# 2) 找到调用结束行并插入正确探针
lines = txt.splitlines()
call = next(i for i, l in enumerate(lines) if "self._prepare_qkv_gate(" in l)
indent = re.match(r"\s*", lines[call]).group(0)
# 找同缩进的 ")" 结束行
close = None
for j in range(call + 1, len(lines)):
    if lines[j].strip() == ")" and re.match(r"\s*", lines[j]).group(0) == indent:
        close = j
        break
assert close is not None, "call close not found"
block = [
    f"{indent}# QFNMX_DBG_QKVG",
    f"{indent}if not globals().get('_qfnmx_dbg_qkvg'):",
    f"{indent}    globals()['_qfnmx_dbg_qkvg'] = True",
    f"{indent}    for _nm, _t in (('q', q), ('k', k), ('v', v), ('gate', gate)):",
    f"{indent}        try:",
    f"{indent}            _f = _t.float()",
    f"{indent}            print('[QFNMX_DBG_QKVG] %s absmax=%.3e nan=%d shape=%s' % (_nm, _f.abs().max().item(), int(_f.isnan().sum()), tuple(_f.shape)), flush=True)",
    f"{indent}        except Exception as e:",
    f"{indent}            print('[QFNMX_DBG_QKVG] %s failed %s' % (_nm, e), flush=True)",
]
lines[close + 1 : close + 1] = block
txt = "\n".join(lines) + "\n"
open(DST, "w").write(txt)
ast.parse(txt)
print("probe inserted after call at line", close + 1)
