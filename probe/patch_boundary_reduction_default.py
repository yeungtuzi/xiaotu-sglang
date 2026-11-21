"""0.5.16 未发布 boundary_reduction facts -> 默认用 'ar'（标准 all-reduce），不报错。"""
p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/layer_boundary/factories.py"
s = open(p).read()
if "QFNMX: 默认 ar" in s:
    print("already")
    raise SystemExit(0)
old = """    strategy = get_exec().comm.boundary_reduction
    if strategy not in ("ar", "rs", "rsv", "rs+rsv"):
        raise ValueError(
            "boundary_reduction must be resolved before model construction"
        )"""
new = """    strategy = get_exec().comm.boundary_reduction
    if not isinstance(strategy, str) or strategy not in ("ar", "rs", "rsv", "rs+rsv"):
        # QFNMX: 默认 ar；MUSA 0.5.16 没有发布 boundary_reduction facts
        strategy = "ar\""""
assert old in s, "anchor missing"
s = s.replace(old, new, 1)
open(p, "w").write(s)
import ast
ast.parse(s)
print("boundary_reduction default -> ar")
