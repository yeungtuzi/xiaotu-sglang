"""打印 get_parallel()/get_forward() 的关键 facts（两棵树通用）。"""
import ast
import sys

root = sys.argv[1]
p = f"{root}/python/sglang/srt/layers/layer_boundary/exit.py"
s = open(p).read()
if "QFNMX_DBG_PARALLEL" in s:
    print("already")
    raise SystemExit(0)
old = """    def finish(self, hidden_states: torch.Tensor):"""
new = """    def finish(self, hidden_states: torch.Tensor):
        # QFNMX_DBG_PARALLEL
        import os as _os

        if _os.environ.get("QFNMX_PROBE", "0") == "1" and not globals().get(
            "_qfnmx_par_done"
        ):
            globals()["_qfnmx_par_done"] = True
            try:
                from sglang.srt.runtime_context import get_forward, get_parallel

                _p = get_parallel()
                _f = get_forward()
                print(
                    "[QFNMX_DBG_PARALLEL] "
                    f"tp={getattr(_p, 'tp_size', None)} attn_tp={getattr(_p, 'attn_tp_size', None)} "
                    f"moe_tp={getattr(_p, 'moe_tp_size', None)} moe_ep={getattr(_p, 'moe_ep_size', None)} "
                    f"attn_cp={getattr(_p, 'attn_cp_size', None)} sp_active={getattr(_f, 'sp_active', None)} "
                    f"defer_moe_finalize={getattr(_f, 'defer_moe_finalize', None)}",
                    flush=True,
                )
            except Exception as e:
                print(f"[QFNMX_DBG_PARALLEL] failed: {e}", flush=True)"""
assert old in s, "anchor"
s = s.replace(old, new, 1)
open(p, "w").write(s)
ast.parse(s)
print("parallel print added to", root)
