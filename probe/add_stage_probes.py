"""层内探针：layer 0 在 attn 前/后、ffn 前/后打印统计。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(p).read()
if "QFNMX_STAGE_PROBE" in s:
    print("already")
    raise SystemExit(0)

helper = '''
def _qfnmx_probe(tag, t):
    """QFNMX_STAGE_PROBE: 一次性数值统计。"""
    import os as _os

    if _os.environ.get("QFNMX_PROBE", "0") != "1":
        return
    try:
        f = t.float()
        print(
            f"[QFNMX_STAGE] {tag} mean={f.mean().item():.3e} std={f.std().item():.3e} "
            f"absmax={f.abs().max().item():.3e} nan={int(f.isnan().sum())}",
            flush=True,
        )
    except Exception as e:  # pragma: no cover
        print(f"[QFNMX_STAGE] {tag} probe failed: {e}", flush=True)


'''
i = s.index("class Qwen4Exp")
s = s[:i] + helper.lstrip("\n") + s[i:]

# ffn 前
old = """        with self.ffn_boundary.exit(forward_batch) as ffn_exit:
            if isinstance(self.mlp, Qwen2MoeSparseMoeBlock):"""
new = """        if getattr(self, "layer_id", -1) == 0:
            _qfnmx_probe("l0_ffn_in", hidden_states)
        with self.ffn_boundary.exit(forward_batch) as ffn_exit:
            if isinstance(self.mlp, Qwen2MoeSparseMoeBlock):"""
assert old in s, "anchor ffn"
s = s.replace(old, new, 1)

# ffn 后
old2 = """        return ffn_exit.finish(hidden_states)"""
new2 = """        if getattr(self, "layer_id", -1) == 0:
            _qfnmx_probe("l0_ffn_out", hidden_states)
        return ffn_exit.finish(hidden_states)"""
assert old2 in s, "anchor ffn out"
s = s.replace(old2, new2, 1)
open(p, "w").write(s)
ast.parse(s)
print("stage probes added")
