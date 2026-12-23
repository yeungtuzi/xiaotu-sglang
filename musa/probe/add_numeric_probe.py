"""一次性数值探针：打印 embed / 若干层的 hidden_states 统计，定位数值断裂点。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(p).read()
if "QFNMX_PROBE" in s:
    print("already")
    raise SystemExit(0)

# embed 之后
old = """            else:
                hidden_states = self.embed_tokens(input_ids)
            residual_batch.start(forward_batch)"""
new = """            else:
                hidden_states = self.embed_tokens(input_ids)
            # QFNMX_PROBE
            if not getattr(self, "_qfnmx_probed", False):
                self._qfnmx_probed = True
                _h = hidden_states.float()
                print(
                    f"[QFNMX_PROBE] embed: shape={tuple(_h.shape)} "
                    f"mean={_h.mean().item():.4e} std={_h.std().item():.4e} "
                    f"nan={int(_h.isnan().sum())} inf={int(_h.isinf().sum())}",
                    flush=True,
                )
            residual_batch.start(forward_batch)"""
assert old in s, "anchor embed"
s = s.replace(old, new, 1)
open(p, "w").write(s)
ast.parse(s)
print("probe added")
