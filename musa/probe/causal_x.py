"""跑 51 与 54 两个前缀相同的 prompt，比较 x / y 的前 51 行。"""
import glob

import torch


def latest(tag):
    fs = sorted(glob.glob(f"/home/mccuseradmin/s5000/probe/moe_{tag}_*.pt"))
    return fs


xs = latest("x")
ys = latest("y")
print("x files:", [f.split("/")[-1] for f in xs])
print("y files:", [f.split("/")[-1] for f in ys])
# 按行数分组
import re  # noqa: E402

def pick(files, rows):
    for f in files:
        if re.search(rf"_{rows}(_\d+)?\.pt$", f):
            return f
    return None


f51x, f54x = pick(xs, 51), pick(xs, 54)
f51y, f54y = pick(ys, 51), pick(ys, 54)
print("使用:", f51x, f54x, f51y, f54y)
if all((f51x, f54x, f51y, f54y)):
    x1 = torch.load(f51x)["x"]
    x2 = torch.load(f54x)["x"]
    y1 = torch.load(f51y)["y"]
    y2 = torch.load(f54y)["y"]
    n = 51
    print(f"x 前 {n} 行最大差 = {float((x1[:n]-x2[:n]).abs().max()):.4e}")
    print(f"y 前 {n} 行最大差 = {float((y1[:n]-y2[:n]).abs().max()):.4e}")
    print(f"x 自身幅值 max = {float(x1.abs().max()):.4f}")
else:
    print("缺少某个 dump，需要先跑两种长度")
