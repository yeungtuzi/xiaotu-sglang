"""MXFP4 打包权重 → bf16 反量化 + 厂商 GEMM 的 MoE（先用 standalone 自测）。
布局（与本 fork 的 P4 一致）：
  w13: uint8 [E, 2I, H/2]（行交织 [g0,u0,g1,u1,...]，偶行=gate，奇行=up）
  s13: uint8 [E, 2I, H/32]（e8m0）
  w2 : uint8 [E, H, I/2]，s2: uint8 [E, H, I/32]
"""
import time, torch, triton, triton.language as tl

LUT = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6],
                   dtype=torch.float32)


@triton.jit
def _deq_kernel(p_ptr, s_ptr, lut_ptr, o_ptr, K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    kb = tl.program_id(1)
    offs = kb * BLOCK + tl.arange(0, BLOCK)
    mask = offs < K
    packed = tl.load(p_ptr + row * (K // 2) + (offs // 2), mask=mask, other=0)
    nib = tl.where(offs % 2 == 0, packed & 0x0F, packed >> 4)
    val = tl.load(lut_ptr + nib.to(tl.int32))
    sc = tl.load(s_ptr + row * (K // 32) + (offs // 32), mask=mask, other=127).to(tl.float32)
    scale = tl.exp2(sc - 127.0)
    tl.store(o_ptr + row * K + offs, (val * scale).to(tl.bfloat16), mask=mask)


def dequant(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """[E, N, K/2] uint8 + [E, N, K/32] uint8 -> bf16 [E, N, K]"""
    E, N, Kh = packed.shape
    K = Kh * 2
    out = torch.empty((E, N, K), dtype=torch.bfloat16, device=packed.device)
    lut = LUT.to(packed.device)
    rows = E * N
    BLOCK = 512
    _deq_kernel[(rows, triton.cdiv(K, BLOCK))](
        packed.reshape(rows, Kh), scales.reshape(rows, K // 32), lut,
        out.reshape(rows, K), K, BLOCK, num_warps=8)
    return out


def fast_moe(hidden_states, w13, s13, w2, s2, topk_weights, topk_ids):
    T = hidden_states.shape[0]
    out = torch.zeros_like(hidden_states)
    used = torch.unique(topk_ids)
    if used.numel() == 0:
        return out
    d13 = dequant(w13[used], s13[used])
    d2 = dequant(w2[used], s2[used])
    ids_cpu = topk_ids
    for j in range(used.numel()):
        e = used[j]
        mask = ids_cpu == e
        rows = mask.any(-1).nonzero().flatten()
        if rows.numel() == 0:
            continue
        w = topk_weights[rows][mask[rows]].unsqueeze(-1).to(torch.bfloat16)
        x = hidden_states[rows]
        h = x @ d13[j].t()
        g = h[:, 0::2]
        u = h[:, 1::2]
        act = torch.nn.functional.silu(g) * u
        y = act @ d2[j].t()
        out.index_add_(0, rows, (y * w).to(out.dtype))
    return out


def bench_decode():
    E, H, I, TOPK, T = 512, 2560, 640, 10, 1
    d = "musa:0"
    w13 = torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8, device=d)
    s13 = torch.randint(120, 135, (E, 2 * I, H // 32), dtype=torch.uint8, device=d)
    w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=d)
    s2 = torch.randint(120, 135, (E, H, I // 32), dtype=torch.uint8, device=d)
    x = torch.randn((T, H), dtype=torch.bfloat16, device=d)
    tw = torch.rand((T, TOPK), dtype=torch.float32, device=d)
    ti = torch.randint(0, E, (T, TOPK), dtype=torch.int32, device=d)
    out = fast_moe(x, w13, s13, w2, s2, tw, ti)
    torch.musa.synchronize()
    n = 20
    t0 = time.perf_counter()
    for _ in range(n):
        out = fast_moe(x, w13, s13, w2, s2, tw, ti)
    torch.musa.synchronize()
    ms = (time.perf_counter() - t0) / n * 1000
    print(f"[decode T={T}] 每层 {ms:.3f} ms ⇒ 48 层 {ms*48:.1f} ms/步", flush=True)

    # 反量化独立计时
    t0 = time.perf_counter()
    for _ in range(20):
        dequant(w13[torch.arange(10, device=d)], s13[:10])
    torch.musa.synchronize()
    print(f"[dequant 10 experts w13] {(time.perf_counter()-t0)/20*1000:.3f} ms", flush=True)


if __name__ == "__main__":
    bench_decode()
