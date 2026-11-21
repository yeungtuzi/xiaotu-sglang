"""检查真实 dump 里的 NaN/Inf 分布。"""
import glob
import re

import torch

P = "/home/mccuseradmin/s5000/probe"


def first(pat):
    fs = glob.glob(f"{P}/{pat}")
    if not fs:
        return None
    fs.sort(key=lambda f: int(re.search(r"_(\d+)\.pt$", f).group(1)))
    return fs[0]


for tag, pat, key in [("cache1-51", "fem_51_*.pt", "cache1"), ("cache1-54", "fem_54_*.pt", "cache1"),
                      ("cache2-51", "fec2_51_*.pt", "cache2"), ("cache2-54", "fec2_54_*.pt", "cache2"),
                      ("cache3-51", "fec3_51_*.pt", "cache3"), ("cache3-54", "fec3_54_*.pt", "cache3")]:
    f = first(pat)
    if f is None:
        print(f"{tag}: 无 dump"); continue
    t = torch.load(f)[key]
    nan = int(torch.isnan(t).sum())
    inf = int(torch.isinf(t).sum())
    print(f"{tag}: shape={tuple(t.shape)} nan={nan} inf={inf} "
          f"|max|={float(t[~torch.isnan(t)].abs().max()) if nan < t.numel() else 'all-nan':.4e}"
          if nan < t.numel() else f"{tag}: 全 nan")
