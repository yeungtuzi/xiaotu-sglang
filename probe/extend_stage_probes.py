"""把 stage 探针扩到多层，并在 tag 里带 layer id。"""
import ast

DST = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(DST).read()
if "QFNMX_STAGE_MULTI" in s:
    print("already")
    raise SystemExit(0)
old_cond = 'if getattr(self, "layer_id", -1) == 0:'
assert old_cond in s, "cond missing"
s = s.replace(
    old_cond,
    'if getattr(self, "layer_id", -1) in (0, 1, 2, 3, 10, 47):  # QFNMX_STAGE_MULTI',
)
# tag 里带 layer id
for tag in ("l0_attn_in", "l0_attn_normed", "l0_ffn_in", "l0_ffn_out"):
    s = s.replace(
        f'_qfnmx_probe("{tag}", hidden_states)',
        f'_qfnmx_probe("%s_{tag}_L{tag[1:2]}" % getattr(self, "layer_id", -1), hidden_states)',
    )
open(DST, "w").write(s)
ast.parse(s)
print("multi-layer probes enabled")
