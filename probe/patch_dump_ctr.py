"""dump 文件名加自增计数器，避免覆盖。"""
import ast

p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(p).read()
if "QFNMX_DUMP_CTR" in s:
    print("already"); raise SystemExit(0)
old = '''                _tmo2.save(
                    {"y": hidden_states.detach().float().cpu()},
                    "/home/mccuseradmin/s5000/probe/moe_y_%d.pt" % hidden_states.shape[0],
                )'''
new = '''                globals()["_qfnmx_ctr"] = globals().get("_qfnmx_ctr", 0) + 1
                _tmo2.save(
                    {"y": hidden_states.detach().float().cpu()},
                    "/home/mccuseradmin/s5000/probe/moe_y_%d_%d.pt"
                    % (hidden_states.shape[0], globals()["_qfnmx_ctr"]),
                )  # QFNMX_DUMP_CTR'''
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new, 1)
ast.parse(s)
open(p, "w").write(s)
print("ctr installed")
