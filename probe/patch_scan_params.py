"""加载后扫描参数：打印 absmax 异常 / NaN 的参数名（QFNMX_SCAN_PARAMS=1）。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/model_loader/loader.py"
s = open(p).read()
if "QFNMX_SCAN_PARAMS" in s:
    print("already")
    raise SystemExit(0)
old = """        logger.info("Load weight end. elapsed=%s"""
new = """        # QFNMX_SCAN_PARAMS
        import os as _os

        if _os.environ.get("QFNMX_SCAN_PARAMS", "0") == "1":
            try:
                _bad = []
                for _n, _p in model.named_parameters():
                    try:
                        _a = _p.detach().float().abs().max().item()
                    except Exception:
                        continue
                    if _a != _a or _a > 100.0:
                        _bad.append((round(_a, 3) if _a == _a else "nan", _n))
                print(
                    f"[QFNMX_SCAN_PARAMS] suspicious={len(_bad)} sample={_bad[:8]}",
                    flush=True,
                )
            except Exception as e:
                print(f"[QFNMX_SCAN_PARAMS] failed: {e}", flush=True)
        logger.info("Load weight end. elapsed=%s"""
assert old in s, "anchor"
s = s.replace(old, new, 1)
open(p, "w").write(s)
ast.parse(s)
print("param scan added")
