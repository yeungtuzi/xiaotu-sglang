"""扩展 QFNMX_LAYER_PROBE：输出 mode/rows/末行统计，且允许多次打印。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(p).read()
if "QFNMX_LAYER_PROBE_V2" in s:
    print("already"); raise SystemExit(0)
old = '''                if i not in _seen:
                    _seen.add(i)'''
new = '''                # QFNMX_LAYER_PROBE_V2: 允许多次打印（prefill vs decode 对比用）
                if len(_seen) < 200 and (i, len(_seen)) not in _seen:
                    _seen.add((i, len(_seen)))'''
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new, 1)
old_p = '''                    print(
                        f"[QFNMX_LAYER_PROBE] layer={i} "
                        f"mean={_h.mean().item():.4e} std={_h.std().item():.4e} "
                        f"absmax={_h.abs().max().item():.4e} "
                        f"nan={int(_h.isnan().sum())} inf={int(_h.isinf().sum())}",
                        flush=True,
                    )'''
new_p = '''                    _fm = str(getattr(forward_batch, "forward_mode", "?"))
                    print(
                        f"[QFNMX_LAYER_PROBE] layer={i} mode={_fm} rows={_h.shape[0]} "
                        f"mean={_h.mean().item():.4e} absmax={_h.abs().max().item():.4e} "
                        f"lastmean={_h[-1].mean().item():.4e} lastabsmax={_h[-1].abs().max().item():.4e}",
                        flush=True,
                    )'''
assert s.count(old_p) == 1, s.count(old_p)
s = s.replace(old_p, new_p, 1)
ast.parse(s)
open(p, "w").write(s)
print("layer probe v2 installed")
