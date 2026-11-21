"""QFNMX_FE_MID 再存 w1 的头部字节 + topk_ids（验证专家编号与权重内容）。"""
p = ("/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/moe/"
     "moe_runner/triton_utils/fused_moe.py")
s = open(p).read()
if "QFNMX_MID_W1" in s:
    print("already"); raise SystemExit(0)
old = '''                        # QFNMX_MID_HID: 同一次调用的输入，避免与其它 dump 配对出错
                        "hidden": hidden_states.detach().float().cpu(),
                    },'''
assert s.count(old) == 1, s.count(old)
new = '''                        # QFNMX_MID_HID: 同一次调用的输入，避免与其它 dump 配对出错
                        "hidden": hidden_states.detach().float().cpu(),
                        # QFNMX_MID_W1: 权重头部字节 + 路由，验证专家编号与打包
                        "w1_shape": tuple(w1.shape),
                        "w1_e0_head": w1[0, 0, :32].detach().cpu().to(torch.int32)
                        if w1.is_floating_point()
                        else w1[0, 0, :32].detach().cpu().to(torch.int32),
                        "w1_e0_half": w1[0, w1.shape[1] // 2, :32].detach().cpu().to(torch.int32),
                        "topk_ids": topk_ids.detach().cpu().to(torch.int32),
                        "topk_weights": topk_weights.detach().float().cpu(),
                    },'''
s = s.replace(old, new, 1)
import ast
ast.parse(s)
open(p + ".midw1_bak", "w").write(open(p).read())
open(p, "w").write(s)
print("mid-w1 installed")
