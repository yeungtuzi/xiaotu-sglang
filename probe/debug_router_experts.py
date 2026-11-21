"""打印 experts 权重 dtype/后端与 topk 输出统计（layer 0，一次）。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen2_moe.py"
s = open(p).read()
if "QFNMX_DBG_ROUTER" in s:
    print("already")
    raise SystemExit(0)
old = """    def _forward_router_experts(self, hidden_states: torch.Tensor):
        # router_logits: (num_tokens, n_experts)
        router_logits, _ = self.gate(hidden_states)
        topk_output = self.topk(hidden_states, router_logits)"""
new = """    def _forward_router_experts(self, hidden_states: torch.Tensor):
        # router_logits: (num_tokens, n_experts)
        router_logits, _ = self.gate(hidden_states)
        topk_output = self.topk(hidden_states, router_logits)
        # QFNMX_DBG_ROUTER
        if getattr(self, "layer_id", -1) == 0 and not globals().get("_qfnmx_dbg_router"):
            globals()["_qfnmx_dbg_router"] = True
            try:
                exp = self.experts
                w13 = getattr(exp, "w13_weight", None)
                tw = getattr(topk_output, "topk_weights", None)
                ti = getattr(topk_output, "topk_ids", None)
                print(
                    "[QFNMX_DBG_ROUTER] "
                    f"w13={None if w13 is None else (w13.dtype, tuple(w13.shape))} "
                    f"backend={getattr(exp, '_mxfp4_backend', None)} "
                    f"s13={None if getattr(exp, 'w13_weight_scale', None) is None else exp.w13_weight_scale.dtype} "
                    f"logits_absmax={router_logits.abs().max().item():.3e} "
                    f"tw_nan={int(tw.isnan().sum()) if tw is not None else 'NA'} "
                    f"ti_max={int(ti.max()) if ti is not None else 'NA'} "
                    f"ti_min={int(ti.min()) if ti is not None else 'NA'}",
                    flush=True,
                )
            except Exception as e:
                print(f"[QFNMX_DBG_ROUTER] failed: {e}", flush=True)"""
assert old in s, "anchor"
s = s.replace(old, new, 1)
open(p, "w").write(s)
ast.parse(s)
print("router debug added")
