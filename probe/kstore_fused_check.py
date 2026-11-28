"""对比融合 kernel `k_norm_rope_store` 与参考实现（norm+weight+rope+量化+分页写）的字节。

用途：J340 在服务里开 XTS_KSTORE_FUSED=1 后 3 个请求就报 illegal memory access，
栈指到 qfnmx_kstore_fused.py:79。这里在 GPU2 上造真实形状（T=8192, D=512, page=64）
先确认「同样的输入下内核是否越界 / 是否逐字节一致」，从而区分
  (a) 内核自身有 bug   还是  (b) 服务里 out_loc 本身就带越界槽位。
"""
import importlib
import os
import sys

import torch

NOPE, ROPE, TOKEN_BYTES, SCALE_DIM, GROUP = 448, 64, 576, 8, 64
FP8_MAX = 448.0
FP8_E4M3_MAX = 448.0


def _ref(kv, weight, eps, freqs_cis, positions, flat, data_base, s_base, T, D):
    """参考实现：与 fused_k_norm_rope_store_musa 的 torch 路径一致。"""
    v = kv.to(torch.float32)
    var = v.pow(2).mean(dim=-1, keepdim=True)
    normed = (v * torch.rsqrt(var + eps)).to(kv.dtype)
    normed = normed * weight.to(normed.dtype)
    # rope：最后 ROPE 维，32 组复数
    x = normed[:, D - ROPE:].to(torch.float32).reshape(T, ROPE // 2, 2)
    fr = freqs_cis[positions.long()]                    # [T, ROPE//2] complex
    out = torch.view_as_complex(x.contiguous()) * fr
    rr = torch.view_as_real(out).reshape(T, ROPE)        # bf16 往返
    rr = rr.to(normed.dtype).to(torch.float32)
    normed = torch.cat([normed[:, :D - ROPE].to(torch.float32), rr], dim=1)
    # 量化（前 NOPE 维，每 64 一个 ue8m0 scale）
    blocks = normed[:, :NOPE].view(T, NOPE // GROUP, GROUP)
    amax = blocks.abs().amax(dim=-1)
    exp = torch.where(amax > 0, torch.ceil(torch.log2(amax / FP8_MAX)),
                      torch.full_like(amax, -127.0)).clamp(-127, 127)
    q = (blocks / torch.exp2(exp).unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    qb = q.view(torch.uint8).view(T, NOPE)
    rb = normed[:, NOPE:].to(torch.bfloat16).view(torch.uint8).view(T, ROPE * 2)
    for t in range(T):
        b = int(data_base[t])
        flat[b:b + NOPE] = qb[t]
        flat[b + NOPE:b + TOKEN_BYTES] = rb[t]
        s = int(s_base[t])
        flat[s:s + 7] = (exp[t] + 127).to(torch.uint8)
        flat[s + 7] = 127


def main():
    dev = "musa"
    T, D, page_size, nblocks = 8192, 512, 64, 1024
    g = torch.Generator().manual_seed(7)
    kv = (torch.randn(T, D, generator=g) * 0.7).to(torch.bfloat16).to(dev)
    weight = torch.randn(D, generator=g).abs().to(torch.bfloat16).to(dev)
    eps = 1e-6
    maxpos = 16384
    fr = torch.zeros(maxpos, ROPE // 2, dtype=torch.complex64, device=dev)
    ang = torch.rand(maxpos, ROPE // 2, generator=g).to(dev) * 6.28
    fr.real = torch.cos(ang); fr.imag = torch.sin(ang)
    positions = torch.arange(T, device=dev, dtype=torch.int64)
    # out_loc 取连续槽位（合法范围内）
    out_loc = torch.arange(T, device=dev, dtype=torch.int64)

    block_stride = ((page_size * (TOKEN_BYTES + SCALE_DIM) + 575) // 576) * 576
    cA = torch.zeros(nblocks, block_stride, dtype=torch.uint8, device=dev)
    cB = torch.zeros(nblocks, block_stride, dtype=torch.uint8, device=dev)
    bi = out_loc // page_size
    pp = out_loc % page_size
    data_base = bi * block_stride + pp * TOKEN_BYTES
    s_base = bi * block_stride + page_size * TOKEN_BYTES + pp * SCALE_DIM

    os.environ["XTS_STORE_LAYOUT"] = "block"
    from sglang.kernels.ops.kvcache.qfnmx_kstore_fused import k_norm_rope_store
    k_norm_rope_store(kv, weight, eps, fr, positions, cA, out_loc, page_size)
    torch.musa.synchronize()
    print("[fused] 内核执行完成，无越界", flush=True)

    _ref(kv, weight, eps, fr, positions, cB.reshape(-1), data_base, s_base, T, D)
    torch.musa.synchronize()
    print("[ref] 参考实现完成", flush=True)

    a = cA.reshape(-1); b = cB.reshape(-1)
    diff = (a != b).nonzero().flatten()
    print(f"[cmp] 不同字节数 = {diff.numel()} / {a.numel()}", flush=True)
    if diff.numel():
        idx = diff[:8].tolist()
        for i in idx:
            print(f"  byte[{i}] fused={int(a[i])} ref={int(b[i])}", flush=True)
        nope_bad = int((a[:len(a)] != b).nonzero().flatten().numel())
        print(f"[cmp] 首个不同位置 {idx[0]}  => {'nope 区' if idx[0] % 37440 < 448 else '其它'}", flush=True)


if __name__ == "__main__":
    main()
