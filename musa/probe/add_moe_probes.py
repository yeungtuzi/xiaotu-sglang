"""MoE 内部探针：专家输出 / 共享专家 / all-reduce 前后的 NaN 行统计。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen2_moe.py"
s = open(p).read()
if "QFNMX_MOE_PROBE" in s:
    print("already")
    raise SystemExit(0)

helper = '''
def _qfnmx_moe_probe(tag, t, lid):
    """QFNMX_MOE_PROBE: 打印 NaN 行数与统计（仅 layer 0）。"""
    import os as _os

    if _os.environ.get("QFNMX_PROBE", "0") != "1" or lid != 0:
        return
    try:
        f = t.float()
        row_nan = f.isnan().any(dim=-1).nonzero().flatten().tolist()[:5]
        print(
            f"[QFNMX_MOE] {tag} shape={tuple(f.shape)} mean={f.mean().item():.3e} "
            f"absmax={f.abs().max().item():.3e} nan={int(f.isnan().sum())} "
            f"bad_rows={row_nan}",
            flush=True,
        )
    except Exception as e:  # pragma: no cover
        print(f"[QFNMX_MOE] {tag} probe failed: {e}", flush=True)


'''
i = s.index("class Qwen2MoeSparseMoeBlock(")
s = s[:i] + helper.lstrip("\n") + s[i:]

old = """            final_hidden_states = self._forward_router_experts(hidden_states)"""
new = """            final_hidden_states = self._forward_router_experts(hidden_states)
            _qfnmx_moe_probe(
                "routed", final_hidden_states, getattr(self, "layer_id", -1)
            )"""
assert old in s, "anchor routed"
s = s.replace(old, new, 1)

old2 = """            if shared_output is not None:
                final_hidden_states = final_hidden_states + shared_output"""
new2 = """            if shared_output is not None:
                _qfnmx_moe_probe(
                    "shared", shared_output, getattr(self, "layer_id", -1)
                )
                final_hidden_states = final_hidden_states + shared_output"""
if old2 in s:
    s = s.replace(old2, new2, 1)

old3 = """                final_hidden_states = tensor_model_parallel_all_reduce(
                    final_hidden_states
                )
                _did_replicated_ar = True"""
new3 = """                final_hidden_states = tensor_model_parallel_all_reduce(
                    final_hidden_states
                )
                _did_replicated_ar = True
                _qfnmx_moe_probe(
                    "after_ar", final_hidden_states, getattr(self, "layer_id", -1)
                )"""
if old3 in s:
    s = s.replace(old3, new3, 1)
open(p, "w").write(s)
ast.parse(s)
print("moe probes added")
