"""逐字节比对 kernel 的 e4m3 解码与 torch。"""
import torch

from sglang.srt.layers.quantization.host_gather import host_embedding_gather

dev = "musa"
vals = torch.arange(256, dtype=torch.int64).to(torch.uint8)
ref = vals.view(torch.float8_e4m3fn).float()          # [256]
tab = vals.to(torch.int32).unsqueeze(1).repeat(1, 8).to(torch.uint8).pin_memory()  # [256, 8]
idx = torch.arange(256, device=dev)
out = host_embedding_gather(tab, idx, None)[:, 0].float().cpu()
bad = (out - ref).abs() > 1e-3
print("num bad:", int(bad.sum()), flush=True)
for i in torch.nonzero(bad).flatten()[:10].tolist():
    print(f"  byte=0x{i:02x} kernel={out[i].item():.6f} torch={ref[i].item():.6f}", flush=True)
