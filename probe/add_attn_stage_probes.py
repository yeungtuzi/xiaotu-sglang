"""attn 阶段探针：_prepare_attn_stage 输出、attn 之后。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(p).read()
if "QFNMX_ATTN_PROBE" in s:
    print("already")
    raise SystemExit(0)
old = """        _qk = _qt_begin('prep')
        hidden_states = self._prepare_attn_stage(
            hidden_states, forward_batch, kwargs.get("ple_batch")
        )"""
new = """        _qk = _qt_begin('prep')
        if getattr(self, "layer_id", -1) == 0:
            _qfnmx_probe("l0_attn_in", hidden_states)
        hidden_states = self._prepare_attn_stage(
            hidden_states, forward_batch, kwargs.get("ple_batch")
        )
        if getattr(self, "layer_id", -1) == 0:
            # QFNMX_ATTN_PROBE: 归一化之后（进入 attention 之前）
            _qfnmx_probe("l0_attn_normed", hidden_states)"""
assert old in s, "anchor"
s = s.replace(old, new, 1)
open(p, "w").write(s)
ast.parse(s)
print("attn probes added")
