"""比较最近两个 dump（同尺寸）。"""
import glob

import torch

fs = sorted(glob.glob("/home/mccuseradmin/s5000/probe/moe_y_*.pt"))
print("files:", [f.split("/")[-1] for f in fs])
if len(fs) >= 2:
    a = torch.load(fs[-1])["y"]
    b = torch.load(fs[-2])["y"]
    if a.shape == b.shape:
        d = float((a - b).abs().max())
        print(f"两次 dump 最大差 = {d:.4e}  {'完全一致 ✓（无行重排）' if d == 0 else '不一致 ✗（存在非确定性/重排）'}")
    else:
        print("shape 不同", tuple(a.shape), tuple(b.shape))
