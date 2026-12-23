"""给 fork 树的 qwen4_exp.py 注入逐层/逐流探针（与 0.5.16 树同一实现）。"""
import ast
import re

DST = "/home/mccuseradmin/s5000/sglang-qsa/python/sglang/srt/models/qwen4_exp.py"
src = open(DST).read()
if "QFNMX_LAYER_PROBE" in src:
    print("already")
    raise SystemExit(0)
lines = src.splitlines()
hits = [i for i, l in enumerate(lines) if l.strip() == "normalized_input = norms.output"]
print("candidates:", len(hits))
assert hits, "anchor missing"
i = hits[0]
indent = re.match(r"\s*", lines[i]).group(0)
block = [
    f"{indent}# QFNMX_LAYER_PROBE",
    f"{indent}if i in (0, 1, 2, 3):",
    f"{indent}    _seen = globals().setdefault('_qfnmx_layer_seen', set())",
    f"{indent}    if i not in _seen:",
    f"{indent}        _seen.add(i)",
    f"{indent}        _h = hidden_states.float()",
    f"{indent}        _w = _h.shape[-1]",
    f"{indent}        _std = [-1.0] * 4",
    f"{indent}        if _h.dim() == 2 and _w % 4 == 0:",
    f"{indent}            _v = _h.view(_h.shape[0], 4, _w // 4)",
    f"{indent}            _std = [round(_v[:, _k].std().item(), 4) for _k in range(4)]",
    f"{indent}        print('[QFNMX_LAYER_PROBE] layer=%%d mean=%%.4e std=%%.4e absmax=%%.4e nan=%%d per_stream=%%s' %% (i, _h.mean().item(), _h.std().item(), _h.abs().max().item(), int(_h.isnan().sum()), _std), flush=True)",
]
lines[i + 1 : i + 1] = block
txt = "\n".join(lines) + "\n"
open(DST, "w").write(txt)
ast.parse(txt)
print("fork probe injected after line", i + 1)
