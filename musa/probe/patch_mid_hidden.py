"""把 hidden_states 存进 QFNMX_FE_MID 的同一个 dict（同一次调用，彻底消除配对问题）。"""
p = ("/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/moe/"
     "moe_runner/triton_utils/fused_moe.py")
s = open(p).read()
if "QFNMX_MID_HID" in s:
    print("already"); raise SystemExit(0)
old = '''                        "num_post": int(num_tokens_post_padded.item()),
                    },'''
assert s.count(old) == 1, s.count(old)
new = '''                        "num_post": int(num_tokens_post_padded.item()),
                        # QFNMX_MID_HID: 同一次调用的输入，避免与其它 dump 配对出错
                        "hidden": hidden_states.detach().float().cpu(),
                    },'''
s = s.replace(old, new, 1)
import ast
ast.parse(s)
open(p + ".midhid_bak", "w").write(open(p).read())
open(p, "w").write(s)
print("mid-hidden installed")
