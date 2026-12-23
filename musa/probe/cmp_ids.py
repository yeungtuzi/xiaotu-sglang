"""比较 51 与 54 两次的 layer0 MoE 输入 x / 输出 y 的前 51 行。"""
import glob
import re

import torch


def pick(tag, rows):
    fs = glob.glob(f"/home/mccuseradmin/s5000/probe/moe_{tag}_{rows}*.pt")
    return sorted(fs)[-1] if fs else None


x51, x54 = pick("x", 51), pick("x", 54)
y51, y54 = pick("y", 51), pick("y", 54)
print("x51:", x51, "\nx54:", x54, "\ny51:", y51, "\ny54:", y54)
if x51 and x54:
    a = torch.load(x51)["x"][:51].float()
    b = torch.load(x54)["x"][:51].float()
    print(f"\nx 前 51 行最大差 = {float((a-b).abs().max()):.4e}   |x|max={float(a.abs().max()):.4e}")
    print("判定:", "x 因果 ✓（layer0 输入不受后续 token 影响）" if float((a-b).abs().max()) < 1e-3 * max(float(a.abs().max()), 1e-9) else "x 非因果 ✗")
if y51 and y54:
    a = torch.load(y51)["y"][:51].float()
    b = torch.load(y54)["y"][:51].float()
    print(f"y 前 51 行最大差 = {float((a-b).abs().max()):.4e}   |y|max={float(a.abs().max()):.4e}")
