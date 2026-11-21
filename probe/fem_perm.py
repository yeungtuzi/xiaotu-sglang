"""检查 cache1 的差异是否是槽位置换（A[i] == B[j]）。"""
import glob
import os

import torch

P = "/home/mccuseradmin/s5000/probe"
fa = sorted(glob.glob(f"{P}/fem_51_*.pt"))
fb = sorted(glob.glob(f"{P}/fem_54_*.pt"))
print("51 dump:", [os.path.basename(x) for x in fa[:2]], "54 dump:", [os.path.basename(x) for x in fb[:2]])
if not fa or not fb:
    raise SystemExit("缺少 dump")
A = torch.load(fa[0])["cache1"]          # [510, 640]
B = torch.load(fb[0])["cache1"]          # [540, 640]
print("A", tuple(A.shape), "B", tuple(B.shape))

n = min(A.shape[0], B.shape[0], 510)
# 1) 直接逐行比
d = (A[:n] - B[:n]).abs().max(dim=1).values
print(f"\n直接比较: 完全相同的行数 = {int((d == 0).sum())}/{n}")

# 2) 检查是否被置换：在 B 里找 A 的每一行
same, near = 0, 0
for i in range(min(n, 120)):
    a = A[i]
    diff = (B[:n] - a).abs().max(dim=1).values
    j = int(diff.argmin())
    if float(diff[j]) == 0.0:
        same += 1
    if float(diff[j]) < 1e-3 * max(float(a.abs().max()), 1e-9):
        near += 1
print(f"在 B 中能精确找到的行 = {same}/{min(n,120)}，近似找到 = {near}/{min(n,120)}")
print("=> 若 near 接近 120：cache1 只是槽位顺序被置换（映射问题）")
print("=> 若 near 接近 0  ：值本身不同（权重/缩放读错）")
