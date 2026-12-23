"""generalize 计时 helper，并给 indexer/attn/o_proj 加计时。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(P).read()
if "QFNMX_TIME_ACC2" in s:
    print("already")
    raise SystemExit(0)

# 1) 替换 helper 为通用版
old_helper_start = s.index("_QFNMX_T_ACC = {")
old_helper_end = s.index("class Qwen4Exp", old_helper_start)
new_helper = '''_QFNMX_T_ACC = {}  # QFNMX_TIME_ACC2


def _qfnmx_t_add(key, dt):
    """QFNMX_TIME_ACC2: 通用分段计时，每 48 次打印一次当前窗口。"""
    import os as _os

    if _os.environ.get("QFNMX_TIME", "0") != "1":
        return
    _QFNMX_T_ACC[key] = _QFNMX_T_ACC.get(key, 0.0) + dt
    _QFNMX_T_ACC["n"] = _QFNMX_T_ACC.get("n", 0) + 1
    if _QFNMX_T_ACC["n"] % 48 == 0:
        items = " ".join(
            "%s=%.1fms" % (k, v * 1e3) for k, v in _QFNMX_T_ACC.items() if k != "n"
        )
        print("[QFNMX_TIME] layers=%d %s" % (_QFNMX_T_ACC["n"], items), flush=True)
        for k in list(_QFNMX_T_ACC):
            if k != "n":
                _QFNMX_T_ACC[k] = 0.0


'''
s = s[:old_helper_start] + new_helper + s[old_helper_end:]

# 2) indexer 计时（is_qsa 分支）
old_idx = """            attention_kwargs["topk_indices"] = self._compute_qsa_topk_indices(
                hidden_states, positions, forward_batch
            )"""
new_idx = """            if _qfos2.environ.get("QFNMX_TIME", "0") == "1":
                import time as _qft2

                torch.musa.synchronize()
                _qi0 = _qft2.perf_counter()
            attention_kwargs["topk_indices"] = self._compute_qsa_topk_indices(
                hidden_states, positions, forward_batch
            )
            if _qfos2.environ.get("QFNMX_TIME", "0") == "1":
                torch.musa.synchronize()
                _qfnmx_t_add("indexer", _qft2.perf_counter() - _qi0)"""
assert old_idx in s, "idx anchor"
s = s.replace(old_idx, new_idx, 1)

# 3) attn 与 o_proj 计时
old_attn = """        attn_output = self.attn(q, k, v, forward_batch, **attention_kwargs)"""
new_attn = """        _qft_timed = _qfos2.environ.get("QFNMX_TIME", "0") == "1"
        if _qft_timed:
            import time as _qft3

            torch.musa.synchronize()
            _qa0 = _qft3.perf_counter()
        attn_output = self.attn(q, k, v, forward_batch, **attention_kwargs)
        if _qft_timed:
            torch.musa.synchronize()
            _qfnmx_t_add("attn", _qft3.perf_counter() - _qa0)"""
assert old_attn in s, "attn anchor"
s = s.replace(old_attn, new_attn, 1)

# 定义 _qfos2（该函数开头没有 qfos）
anchor = """        attn_output = self.attn(q, k, v, forward_batch, **attention_kwargs)"""
s = s.replace(
    anchor,
    """        import os as _qfos2

""" + anchor,
    1,
)
open(P, "w").write(s)
ast.parse(s)
print("attn timers added")
