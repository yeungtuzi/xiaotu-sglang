"""比较两个 qsa_idx dump。"""
import glob
import re

import torch

fs = sorted(glob.glob("/home/mccuseradmin/s5000/probe/qsa_idx_*.pt"))
print("files:", [f.split("/")[-1] for f in fs])
by = {}
for f in fs:
    m = re.search(r"qsa_idx_(\d+)_\d+\.pt$", f)
    if m:
        by[int(m.group(1))] = f
print("按长度:", {k: v.split('/')[-1] for k, v in by.items()})
if 51 in by and 54 in by:
    a = torch.load(by[51])["idx"]
    b = torch.load(by[54])["idx"]
    print("idx shapes:", tuple(a.shape), tuple(b.shape))
    n = min(a.shape[0], b.shape[0])
    same = int((a[:n] == b[:n]).all(dim=-1).sum())
    print(f"前 {n} 行完全相同的行数: {same}/{n}")
    for r in range(min(6, n)):
        print(f"  row{r}: 51→{a[r].tolist()[:12]}")
        print(f"        54→{b[r].tolist()[:12]}")
