import shutil, sys
P = "/h/sglang-qsa/python/sglang/srt/models/deepseek_v4.py"
s = open(P).read()
if "[layer-t]" in s:
    print("already patched"); sys.exit(0)
shutil.copy2(P, P + ".bak_lt_j232")

marker = "logger = logging.getLogger(__name__)\n"
assert marker in s
s = s.replace(marker, marker + '''
import time as _qfn_time
_QFN_LT = {"attn": 0.0, "eng": 0.0, "n": 0}
''', 1)

old_attn = '''    def _run_boundary_attention(
        self, hidden_states, positions, forward_batch, quantized
    ):
        return self.self_attn(
            x=hidden_states,
            positions=positions,
            forward_batch=forward_batch,
            x_quant=quantized,
            defer_all_reduce=True,
        )
'''
new_attn = '''    def _run_boundary_attention(
        self, hidden_states, positions, forward_batch, quantized
    ):
        _lt = __import__("os").environ.get("QFNMX_LAYER_TIMING") == "1"
        _t0 = _qfn_time.perf_counter() if _lt else 0.0
        _r = self.self_attn(
            x=hidden_states,
            positions=positions,
            forward_batch=forward_batch,
            x_quant=quantized,
            defer_all_reduce=True,
        )
        if _lt:
            _QFN_LT["attn"] += _qfn_time.perf_counter() - _t0
            _QFN_LT["n"] += 1
            if _QFN_LT["n"] % 40 == 0:
                print(f"[layer-t] n={_QFN_LT['n']} attn={_QFN_LT['attn']/40*1000:.2f} "
                      f"eng={_QFN_LT['eng']/40*1000:.2f} ms/layer", flush=True)
                _QFN_LT["attn"] = 0.0
                _QFN_LT["eng"] = 0.0
        return _r
'''
assert old_attn in s
s = s.replace(old_attn, new_attn, 1)

old_eng = '''            engram = self.layers[i].engram
            if engram is not None:
'''
new_eng = '''            engram = self.layers[i].engram
            _lt2 = __import__("os").environ.get("QFNMX_LAYER_TIMING") == "1"
            _e0 = _qfn_time.perf_counter() if _lt2 else 0.0
            if engram is not None:
'''
assert old_eng in s
s = s.replace(old_eng, new_eng, 1)

old_after = '''                state = state.with_residual(hidden_states)
                if _is_cuda:
                    hidden_states = residual_batch.set_written(state, forward_batch)
'''
new_after = '''                state = state.with_residual(hidden_states)
                if _is_cuda:
                    hidden_states = residual_batch.set_written(state, forward_batch)
            if _lt2:
                _QFN_LT["eng"] += _qfn_time.perf_counter() - _e0
'''
assert old_after in s
s = s.replace(old_after, new_after, 1)
open(P, "w").write(s)
print("patched layer timing")
