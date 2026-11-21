"""比较 51 vs 54 token 两次 dump 的前 51 行（因果性检验）。"""
import torch

a = torch.load("/home/mccuseradmin/s5000/probe/moe_y_51.pt")["y"]
b = torch.load("/home/mccuseradmin/s5000/probe/moe_y_54.pt")["y"]
n = 51
print("shapes", tuple(a.shape), tuple(b.shape))
d = (a[:n] - b[:n]).abs()
print(f"前 {n} 行: maxdiff={float(d.max()):.4e}  相对={float(d.max() / b[:n].abs().max()):.3e}")
per = d.max(dim=-1).values
print("逐行最大差 前10:", [round(float(x), 5) for x in per[:10]])
print("逐行最大差 后10:", [round(float(x), 5) for x in per[-10:]])
