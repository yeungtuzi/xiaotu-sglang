"""HC Triton kernel vs 同文件 torch 分支 对拍。"""
import sys

import torch

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
from sglang.srt.layers.hyperconnection import (  # noqa: E402
    _qfnmx_hc_combine_impl,
    _qfnmx_hc_mix_tail_impl,
)

dev = "musa"
torch.manual_seed(0)
hc, hs, rows = 4, 512, 8

# --- mix_tail: out = mean_g(sigmoid(m_g) * h_g)
M = torch.randn(rows, hc, hs, device=dev, dtype=torch.bfloat16) * 2
H = torch.randn(rows, hc, hs, device=dev, dtype=torch.bfloat16)
out_k = _qfnmx_hc_mix_tail_impl(M.reshape(rows, -1), H.reshape(rows, -1), hc, hs)
ref = (torch.sigmoid(M) * H).mean(dim=-2)
rel = float((out_k.float() - ref.float()).abs().max() / ref.float().abs().max())
print(f"mix_tail : rel={rel:.3e} {'OK' if rel < 2e-2 else 'XX 错'}  "
      f"got[0,0]={float(out_k[0, 0]):.5f} ref[0,0]={float(ref[0, 0]):.5f}", flush=True)

# --- combine: out_g = res_g + bo * w_g
RES = torch.randn(rows, hc, hs, device=dev, dtype=torch.bfloat16)
BO = torch.randn(rows, hs, device=dev, dtype=torch.bfloat16)
BW = 2 * torch.sigmoid(torch.randn(rows, hc, device=dev) / hc)
out_c = _qfnmx_hc_combine_impl(RES.reshape(rows, -1), BO, BW, hc, hs)
ref_c = (RES + BO.unsqueeze(-2) * BW.unsqueeze(-1)).reshape(rows, -1)
rel_c = float((out_c.float() - ref_c.float()).abs().max() / ref_c.float().abs().max())
print(f"combine  : rel={rel_c:.3e} {'OK' if rel_c < 2e-2 else 'XX 错'}  "
      f"got[0,0]={float(out_c[0, 0]):.5f} ref[0,0]={float(ref_c[0, 0]):.5f}", flush=True)
