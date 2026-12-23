"""逐层数值探针：第 0/1/2/3/47 层后打印 hidden 统计。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(p).read()
if "QFNMX_LAYER_PROBE" in s:
    print("already")
    raise SystemExit(0)
old = """            normalized_input = norms.output

        if breakable_ple:"""
new = """            normalized_input = norms.output
            # QFNMX_LAYER_PROBE
            if i in (0, 1, 2, 3, 47) and not getattr(self, "_qfnmx_lp", None):
                pass
            if i in (0, 1, 2, 3, 47):
                _seen = getattr(self, "_qfnmx_layer_seen", None)
                if _seen is None:
                    _seen = set()
                    self._qfnmx_layer_seen = _seen
                if i not in _seen:
                    _seen.add(i)
                    _h = hidden_states.float()
                    print(
                        f"[QFNMX_LAYER_PROBE] layer={i} "
                        f"mean={_h.mean().item():.4e} std={_h.std().item():.4e} "
                        f"absmax={_h.abs().max().item():.4e} "
                        f"nan={int(_h.isnan().sum())} inf={int(_h.isinf().sum())}",
                        flush=True,
                    )

        if breakable_ple:"""
assert old in s, "anchor"
s = s.replace(old, new, 1)
open(p, "w").write(s)
ast.parse(s)
print("layer probes added")
