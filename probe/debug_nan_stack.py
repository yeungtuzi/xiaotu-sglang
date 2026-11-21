"""首次出现 NaN 时打印调用栈。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen2_moe.py"
s = open(p).read()
if "QFNMX_NAN_STACK" in s:
    print("already")
    raise SystemExit(0)
old = """        row_nan = f.isnan().any(dim=-1).nonzero().flatten().tolist()[:5]"""
new = """        row_nan = f.isnan().any(dim=-1).nonzero().flatten().tolist()[:5]
        # QFNMX_NAN_STACK: 首次 NaN 打印栈
        if int(f.isnan().sum()) and not globals().get("_qfnmx_nan_stack_done"):
            globals()["_qfnmx_nan_stack_done"] = True
            import traceback as _tb

            print(
                "[QFNMX_NAN_STACK] " + "".join(_tb.format_stack()[-12:]),
                flush=True,
            )"""
assert old in s, "anchor"
s = s.replace(old, new, 1)
open(p, "w").write(s)
ast.parse(s)
print("nan stack debug added")
