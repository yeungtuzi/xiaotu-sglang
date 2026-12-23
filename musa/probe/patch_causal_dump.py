"""layer0 MoE 输出按行数命名落盘（允许多次，用于因果性检验）。"""
import ast

p = "/home/mccuseradmin/s5000/sglang_dummy"  # placeholder
p = "/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/models/qwen4_exp.py"
s = open(p).read()
if "QFNMX_CAUSAL" in s:
    print("already"); raise SystemExit(0)
old = '''                if (
                _omo2.environ.get("QFNMX_MOE_DUMP") == "1"'''
# 直接在 QFNMX_MOE_DUMP2_OUT 的保存处替换文件名与去重逻辑
old2 = '''                _tmo2.save({"y": hidden_states.detach().float().cpu()},
                           "/home/mccuseradmin/s5000/probe/moe_dump_out.pt")'''
new2 = '''                _tmo2.save(
                    {"y": hidden_states.detach().float().cpu()},
                    "/home/mccuseradmin/s5000/probe/moe_y_%d.pt" % hidden_states.shape[0],
                )  # QFNMX_CAUSAL'''
if s.count(old2) == 1:
    s = s.replace(old2, new2, 1)
    # 去掉"只存一次"的限制
    s = s.replace('''                and globals().get("_qfnmx_moe_d2")
                and not globals().get("_qfnmx_moe_d2o")
            ):
                globals()["_qfnmx_moe_d2o"] = True''', '''                and globals().get("_qfnmx_moe_d2")
            ):  # QFNMX_CAUSAL multi''')
    ast.parse(s)
    open(p, "w").write(s)
    print("causal dump installed")
else:
    print("anchor missing", s.count(old2))
