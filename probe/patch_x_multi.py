"""输入转储改为按行数命名、允许多次。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(p).read()
if "QFNMX_X_MULTI" in s:
    print("already"); raise SystemExit(0)
old = '''                _tmd2.save({"x": hidden_states.detach().float().cpu()},
                           "/home/mccuseradmin/s5000/probe/moe_dump.pt")'''
new = '''                _tmd2.save(
                    {"x": hidden_states.detach().float().cpu()},
                    "/home/mccuseradmin/s5000/probe/moe_x_%d.pt" % hidden_states.shape[0],
                )  # QFNMX_X_MULTI'''
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new, 1)
s = s.replace('''                and forward_batch.forward_mode.is_extend()
                and not globals().get("_qfnmx_moe_d2")
            ):
                globals()["_qfnmx_moe_d2"] = True''', '''                and forward_batch.forward_mode.is_extend()
            ):  # QFNMX_X_MULTI multi''')
ast.parse(s)
open(p, "w").write(s)
print("x multi installed")
