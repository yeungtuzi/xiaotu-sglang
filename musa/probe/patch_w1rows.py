"""dump w1[0] 全部 640 行的前 8 字节，一次定出 gate/up 的行置换。"""
p = ("/home/mccuseradmin/s5000/sgl-musa-0516/python/sglang/srt/layers/moe/"
     "moe_runner/triton_utils/fused_moe.py")
s = open(p).read()
if "QFNMX_W1ROWS" in s:
    print("already"); raise SystemExit(0)
old = '''                        "topk_weights": topk_weights.detach().float().cpu(),'''
assert s.count(old) == 1, s.count(old)
new = '''                        "topk_weights": topk_weights.detach().float().cpu(),
                        # QFNMX_W1ROWS: w1[0] 全部行的前 8 字节，用于一次定出 gate/up 行置换
                        "w1_e0_rows8": w1[0, :, :8].detach().cpu().to(torch.int32),
                        "w1_e0_rows8_e1": w1[1, :, :8].detach().cpu().to(torch.int32),'''
s = s.replace(old, new, 1)
import ast
ast.parse(s)
open(p + ".w1rows_bak", "w").write(open(p).read())
open(p, "w").write(s)
print("w1-rows installed")
