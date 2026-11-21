"""高效 MXFP4 -> fp16 反量化（32 位向量化读写），测带宽。"""
import time

import torch
import triton
import triton.language as tl


@triton.jit
def _deq_fast(W, S, OUT, N: tl.constexpr, K: tl.constexpr, B32: tl.constexpr):
    """每个 program 处理一行的一段：B32 个 uint32 = 8*B32 个 k 值。"""
    n = tl.program_id(0)
    blk = tl.program_id(1)
    idx = blk * B32 + tl.arange(0, B32)
    w32 = tl.load(W.to(tl.pointer_type(tl.int32)) + n * (K // 8) + idx)   # [B32]
    sc = tl.load(S + n * (K // 32) + (idx * 8) // 32)                      # [B32] 每 uint32 一个块尺度？不对，用下面统一
    # 展开 4 字节 -> 8 个 nibble -> 8 个 fp16
    outs = tl.zeros((B32, 8), tl.int32)
    for j in range(8):
        byte = (w32 >> (8 * (j // 2))) & 0xFF
        nib = (byte >> (4 * (j % 2))) & 0xF
        m = nib & 7
        sgn = (nib >> 3) & 1
        bits = ((14 + (m >> 1)) << 10) | ((m & 1) << 9)
        bits = tl.where(m >= 2, bits, tl.where(m == 1, 0x3800, 0)) | (sgn << 15)
        s = tl.load(S + n * (K // 32) + (idx * 8 + j) // 32)
        bits = bits + ((s.to(tl.int32) - 127) << 10)
        outs = tl.where(tl.arange(0, 8)[None, :] == j, bits[:, None], outs)
    # 写 8 个 fp16（连续）
    o = blk * B32 * 8 + tl.arange(0, B32)[:, None] * 8 + tl.arange(0, 8)[None, :]
    tl.store(OUT + n * K + o, outs.to(tl.uint16).to(tl.float16, bitcast=True))


dev = "musa"
N, K = 640, 2560
W = torch.randint(0, 256, (N, K // 2), device=dev, dtype=torch.uint8)
S = torch.full((N, K // 32), 127, device=dev, dtype=torch.uint8)
OUT = torch.zeros(N, K, device=dev, dtype=torch.float16)
B32 = 32
grid = (N, (K // 8) // B32)
_deq_fast[grid](W, S, OUT, N, K, B32)
torch.musa.synchronize()
e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], device=dev)
lo = e2m1[(W & 0xF).long()]
hi = e2m1[((W >> 4) & 0xF).long()]
ref = (torch.stack((lo, hi), -1).reshape(N, K)).half()
err = float((OUT.float() - ref.float()).abs().max())
print(f"fast-deq max_err={err:.4e}", flush=True)
for _ in range(3):
    _deq_fast[grid](W, S, OUT, N, K, B32)
torch.musa.synchronize()
t0 = time.perf_counter()
R = 30
for _ in range(R):
    _deq_fast[grid](W, S, OUT, N, K, B32)
torch.musa.synchronize()
ms = (time.perf_counter() - t0) / R * 1e3
gb = (N * K / 2 + N * K / 32 + N * K * 2) / 1e9
print(f"fast-deq {ms:.4f} ms  {gb/ms*1e3:.0f} GB/s  ({gb*1e3:.1f} MB)", flush=True)
print(f"预计 48 层 MoE 反量化: {ms*512*48/1000:.0f} ms", flush=True)
