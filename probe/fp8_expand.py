"""MXFP4 → FP8 e4m3 无损展开（按 k=s-127 的 256 项 LUT，逐字节 1 次查表输出 2 个 fp8）
   与 torch.float8_e4m3fn 的 cast 结果一致性自测。"""
import torch, triton, triton.language as tl

KOFF, NLUT = 16, 33   # k ∈ [-16, 16]


def build_lut(device):
    """lut[k_idx, byte] -> uint16（低字节=偶数元素）"""
    lut = torch.zeros((NLUT, 256), dtype=torch.int32)
    nib_vals = torch.tensor([0., .5, 1, 1.5, 2, 3, 4, 6, 0., -.5, -1, -1.5, -2, -3, -4, -6])
    for ki in range(NLUT):
        k = ki - KOFF
        vals = nib_vals * (2.0 ** k)
        f8 = vals.to(torch.float8_e4m3fn).view(torch.uint8).to(torch.int32)   # [16]
        b = torch.arange(256, dtype=torch.int32)
        lo = f8[b & 0xF]
        hi = f8[(b >> 4) & 0xF]
        lut[ki] = (hi << 8) | lo
    return lut.to(device)


@triton.jit
def _expand_kernel(p_ptr, s_ptr, lut_ptr, o16_ptr, K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    kb = tl.program_id(1)
    HB: tl.constexpr = K // 2
    off = kb * BLOCK + tl.arange(0, BLOCK)
    m = off < HB
    b = tl.load(p_ptr + row * HB + off, mask=m, other=0).to(tl.int32)
    sc = tl.load(s_ptr + row * (K // 32) + (off // 16), mask=m, other=127).to(tl.int32)
    ki = tl.minimum(tl.maximum(sc - 127 + 16, 0), 32)
    v = tl.load(lut_ptr + ki * 256 + b)
    tl.store(o16_ptr + row * HB + off, v.to(tl.uint16), mask=m)


def expand(packed: torch.Tensor, scales: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    E, N, Kh = packed.shape
    K = Kh * 2
    out = torch.empty((E, N, K), dtype=torch.uint8, device=packed.device)
    rows = E * N
    BLOCK = 1024
    _expand_kernel[(rows, triton.cdiv(K // 2, BLOCK))](
        packed.reshape(rows, Kh), scales.reshape(rows, K // 32), lut,
        out.view(torch.uint16).reshape(rows, K // 2), K, BLOCK, num_warps=8)
    return out.view(torch.float8_e4m3fn)


if __name__ == "__main__":
    d = "musa:0"
    torch.manual_seed(0)
    lut = build_lut(d)
    E, N, K = 4, 640, 2560
    pk = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device=d)
    # 用真实权重分布附近的尺度：k ∈ [-9,-4]
    sc = torch.randint(127 - 9, 127 - 4 + 1, (E, N, K // 32), dtype=torch.uint8, device=d)
    got = expand(pk, sc, lut).float()
    # 参考：torch 解码再 cast
    lutv = torch.tensor([0., .5, 1, 1.5, 2, 3, 4, 6, 0., -.5, -1, -1.5, -2, -3, -4, -6], device=d)
    lo = (pk & 0x0F).long(); hi = (pk >> 4).long()
    nib = torch.stack([lo, hi], -1).reshape(E, N, K)
    want = lutv[nib] * torch.exp2(sc.float().reshape(E, N, K // 32) - 127.0).repeat_interleave(32, -1)
    wantf8 = want.to(torch.float8_e4m3fn).float()
    diff = (got - wantf8).abs()
    print(f"元素={want.numel()} 不一致={int((diff>0).sum())} max|diff|={float(diff.max()):.3e}", flush=True)
    print("值域", float(want.min()), float(want.max()), flush=True)
