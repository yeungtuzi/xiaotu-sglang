"""给 MoE 与 attention 分段计时（QFNMX_TIME=1），每 48 层打印一次累计。"""
import ast
import re

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(P).read()
if "QFNMX_TIME_ACC" in s:
    print("already")
    raise SystemExit(0)

helper = '''
_QFNMX_T_ACC = {"ffn": 0.0, "n": 0}


def _qfnmx_t_add(key, dt):
    """QFNMX_TIME_ACC: 累计分段耗时。"""
    import os as _os

    if _os.environ.get("QFNMX_TIME", "0") != "1":
        return
    _QFNMX_T_ACC[key] = _QFNMX_T_ACC.get(key, 0.0) + dt
    if key == "n":
        return
    _QFNMX_T_ACC["n"] = _QFNMX_T_ACC.get("n", 0) + 1
    if _QFNMX_T_ACC["n"] % 48 == 0:
        print(
            "[QFNMX_TIME] layers=%d ffn_total=%.1f ms attn_total=%.1f ms"
            % (
                _QFNMX_T_ACC["n"],
                _QFNMX_T_ACC.get("ffn", 0.0) * 1e3,
                _QFNMX_T_ACC.get("attn", 0.0) * 1e3,
            ),
            flush=True,
        )
        _QFNMX_T_ACC["ffn"] = 0.0
        _QFNMX_T_ACC["attn"] = 0.0


'''
i = s.index("class Qwen4Exp")
s = s[:i] + helper.lstrip("\n") + s[i:]

# MoE 段计时
old = """        with self.ffn_boundary.exit(forward_batch) as ffn_exit:
            if isinstance(self.mlp, Qwen2MoeSparseMoeBlock):"""
new = """        import os as _qfos
        import time as _qftime

        _qft_on = _qfos.environ.get("QFNMX_TIME", "0") == "1"
        if _qft_on:
            torch.musa.synchronize()
            _qft0 = _qftime.perf_counter()
        with self.ffn_boundary.exit(forward_batch) as ffn_exit:
            if isinstance(self.mlp, Qwen2MoeSparseMoeBlock):"""
assert old in s, "ffn anchor"
s = s.replace(old, new, 1)

old2 = """        return ffn_exit.finish(hidden_states)"""
new2 = """        if _qft_on:
            torch.musa.synchronize()
            _qfnmx_t_add("ffn", _qftime.perf_counter() - _qft0)
        return ffn_exit.finish(hidden_states)"""
assert old2 in s, "ffn ret anchor"
s = s.replace(old2, new2, 1)
open(P, "w").write(s)
ast.parse(s)
print("stage timer added")
