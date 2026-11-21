"""用真实 indices 对比：现有 QSA prefill kernel vs 分块复用 kernel。

判据：同一份 q/k/v/indices 下，两者输出逐元素一致（bf16 舍入级），并对比耗时。
"""
import sys
import time

import torch

sys.path.insert(0, "/home/mccuseradmin/s5000/sgl-musa-0516/python")
from sglang.srt.layers.attention.qsa import sparse_attn as SA  # noqa: E402

BLK = 4
GP2 = 16
sys.path.insert(0, "/home/mccuseradmin/s5000/probe")
from qsa_tiled_lib import _qsa_tiled, build_union_mask  # noqa: E402

d = torch.load("/home/mccuseradmin/s5000/probe/qsa_dump.pt", map_location="cpu", weights_only=False)
idx_cpu = d["idx"]
rows, topk = idx_cpu.shape
print(f"real indices: rows={rows} topk={topk}", flush=True)

dev = "musa"
torch.manual_seed(0)
idx = idx_cpu.to(dev).to(torch.int32)
ntok = int(idx.max()) + 1
G, D = 12, 256
q = (torch.randn(rows, G, D, device=dev) * 0.1).to(torch.bfloat16)
k = (torch.randn(ntok, 1, D, device=dev) * 0.1).to(torch.bfloat16)
v = (torch.randn(ntok, 1, D, device=dev) * 0.1).to(torch.bfloat16)
cu = torch.tensor([0, rows], dtype=torch.int32, device=dev)
scale = 1.0 / (D ** 0.5)

# ---- 现有 kernel ----
SA._MUSA_CONFIGS = [(32, (32, 4, 2)), (256, (64, 4, 2)), (float("inf"), (64, 4, 2))]
out_ref = SA.sparse_gqa_fwd_interface_triton(q, k, v, rows, idx, cu, scale)
torch.musa.synchronize()
t0 = time.perf_counter()
for _ in range(3):
    out_ref = SA.sparse_gqa_fwd_interface_triton(q, k, v, rows, idx, cu, scale)
torch.musa.synchronize()
ms_ref = (time.perf_counter() - t0) / 3 * 1e3
print(f"现有 kernel:  {ms_ref:8.2f} ms", flush=True)

# ---- 分块 kernel ----
for TILE_R in (2, 4):
    t0 = time.perf_counter()
    ub, mb, U_tok = build_union_mask(idx, TILE_R)
    torch.musa.synchronize()
    build_ms = (time.perf_counter() - t0) * 1e3
    n_tiles = (rows + TILE_R - 1) // TILE_R
    out = torch.zeros(rows, G, D, device=dev, dtype=torch.bfloat16)
    args = (q, k, v, ub, mb, out, TILE_R, rows, G, GP2, TILE_R * GP2, D, 64,
            q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(2),
            v.stride(0), v.stride(2), ub.stride(0), ub.stride(1),
            mb.stride(0), mb.stride(1), mb.stride(2), scale)
    try:
        _qsa_tiled[(n_tiles,)](*args, num_warps=8)
        torch.musa.synchronize()
    except Exception as ex:
        print(f"TILE_R={TILE_R}: FAIL {type(ex).__name__}: {str(ex)[:200]}", flush=True)
        continue
    a = out.float()
    b = out_ref.float()
    rel = float((a - b).abs().max() / b.abs().max())
    cos = float((a.flatten() * b.flatten()).sum() / (a.norm() * b.norm()))
    bad = int(((a - b).abs().amax(-1).amax(-1) > 1e-2).sum())
    _qsa_tiled[(n_tiles,)](*args, num_warps=8)
    torch.musa.synchronize()
    t0 = time.perf_counter()
    for _ in range(3):
        _qsa_tiled[(n_tiles,)](*args, num_warps=8)
    torch.musa.synchronize()
    ms = (time.perf_counter() - t0) / 3 * 1e3
    print(f"TILE_R={TILE_R}: kernel={ms:8.2f} ms (build={build_ms:6.2f}) "
          f"rel={rel:.3e} cos={cos:.6f} 异常行={bad}/{rows} 加速={ms_ref/ms:.2f}x", flush=True)
