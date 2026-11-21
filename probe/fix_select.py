"""按计数器最小值选取（= 该请求第一次调用 = layer0），重做比较。"""
import glob
import os
import re

import torch

P = "/home/mccuseradmin/s5000/probe"


def first(pat):
    fs = glob.glob(f"{P}/{pat}")
    if not fs:
        return None
    fs.sort(key=lambda f: int(re.search(r"_(\d+)\.pt$", f).group(1)))
    return fs[0]


a = first("fe_51_*.pt"); b = first("fe_54_*.pt")
print("FE 首次调用:", os.path.basename(a), "vs", os.path.basename(b))
A = torch.load(a); B = torch.load(b)
n = min(A["topk_ids"].shape[0], B["topk_ids"].shape[0], 51)
dh = float((A["hidden"][:n] - B["hidden"][:n]).abs().max())
di = int((A["topk_ids"][:n] != B["topk_ids"][:n]).sum())
dw = float((A["topk_weights"][:n] - B["topk_weights"][:n]).abs().max())
print(f"  hidden 差={dh:.4e}  topk_ids 不同={di}  weights 差={dw:.4e}")

a2 = first("fem_51_*.pt"); b2 = first("fem_54_*.pt")
print("\nFEM 首次调用:", os.path.basename(a2), "vs", os.path.basename(b2))
A2 = torch.load(a2); B2 = torch.load(b2)
ca, cb = A2["cache1"], B2["cache1"]
m = min(ca.shape[0], cb.shape[0], 510)
d = (ca[:m] - cb[:m]).abs().max(dim=1).values
print(f"  cache1 前 {m} 行：完全相同行数 = {int((d == 0).sum())}/{m}，"
      f"最大差 = {float(d.max()):.4e}，幅值 = {float(ca[:m].abs().max()):.4e}")
print("  判定:", "第一 GEMM 因果 ✓" if float(d.max()) <= 1e-3 * max(float(ca[:m].abs().max()), 1e-9)
      else "第一 GEMM 非因果 ✗")
