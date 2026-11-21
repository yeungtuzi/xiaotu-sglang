"""hyperconnection._mix_compute/_combine_compute 计时 + 权重形状打印。"""
import ast

P = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/hyperconnection.py"
s = open(P).read()
if "QFNMX_HC_TIMER" in s:
    print("already")
    raise SystemExit(0)

old_mix = """        def _mix_compute(
            hyper_input_normed: torch.Tensor,
            input_mix_weight_down: torch.Tensor,
            input_mix_weight_up: torch.Tensor,
            hc: int,
            hs: int,
        ) -> torch.Tensor:
            input_mix_weight = F.silu("""
new_mix = """        def _mix_compute(
            hyper_input_normed: torch.Tensor,
            input_mix_weight_down: torch.Tensor,
            input_mix_weight_up: torch.Tensor,
            hc: int,
            hs: int,
        ) -> torch.Tensor:
            # QFNMX_HC_TIMER
            import os as _os_hc

            _timed = _os_hc.environ.get("QFNMX_HC_TIMER", "0") == "1"
            if _timed:
                import time as _t_hc

                torch.musa.synchronize()
                _t0_hc = _t_hc.perf_counter()
                _stats = globals().setdefault("_QFNMX_HC_STATS", {"n": 0, "mix": 0.0, "comb": 0.0, "shape": None})
                _stats["shape"] = (
                    tuple(hyper_input_normed.shape),
                    tuple(input_mix_weight_down.shape),
                    tuple(input_mix_weight_up.shape),
                    input_mix_weight_down.dtype,
                )
            input_mix_weight = F.silu("""
assert old_mix in s, "mix anchor"
s = s.replace(old_mix, new_mix, 1)

old_mix_ret = """            output = (
                input_mix_weight * hyper_input_normed.unflatten(-1, (hc, hs))
            ).mean(dim=-2)
            return output"""
new_mix_ret = """            output = (
                input_mix_weight * hyper_input_normed.unflatten(-1, (hc, hs))
            ).mean(dim=-2)
            if _timed:
                torch.musa.synchronize()
                _stats["mix"] += _t_hc.perf_counter() - _t0_hc
                _stats["n"] += 1
                if _stats["n"] % 96 == 0:
                    print(
                        "[QFNMX_HC] n=%d mix=%.1fms shapes=%s"
                        % (_stats["n"], _stats["mix"] * 1e3, _stats["shape"]),
                        flush=True,
                    )
                    _stats["mix"] = 0.0
            return output"""
assert old_mix_ret in s, "mix ret anchor"
s = s.replace(old_mix_ret, new_mix_ret, 1)
open(P, "w").write(s)
ast.parse(s)
print("hc timer installed")
