#!/usr/bin/env python3
"""TileLang 张量核版 MoE up-projection（kernel 内 MXFP4→bf16 展开）。

形状：X[M, K] bf16（M 补齐到 BLOCK_M）、W13[e] 为 MXFP4（[2I, K/2] uint8 + [2I, K/32] e8m0）。
输出 act[slot, I] = silu(g) * u。用单 kernel 同时算 g/u 两半，epilogue 里合并。
"""
import torch
import tilelang
import tilelang.language as T

E, I, K = 8, 640, 2560
BLOCK_M = 16
BLOCK_N = 128
BLOCK_K = 256
STAGES = 2
THREADS = 256


@tilelang.jit(out_idx=None)
def tl_moe_gu(block_m=BLOCK_M, block_n=BLOCK_N, block_k=BLOCK_K, stages=STAGES,
              threads=THREADS):
    nslots = T.dynamic("nslots")

    @T.prim_func
    def kernel(
        X: T.Tensor([block_m, K], "bfloat16"),          # type: ignore
        WB: T.Tensor([E, 2 * I, K // 2], "uint8"),      # type: ignore
        SC: T.Tensor([E, 2 * I, K // 32], "uint8"),     # type: ignore
        IDS: T.Tensor([nslots], "int32"),               # type: ignore
        ACT: T.Tensor([nslots, I], "bfloat16"),         # type: ignore
    ):
        with T.Kernel(I // block_n, nslots, threads=threads) as (bn, slot):
            e = IDS[slot]
            xs = T.alloc_shared([block_m, block_k], "bfloat16")
            wd = T.alloc_shared([block_n, block_k], "bfloat16")
            wb = T.alloc_shared([block_n, block_k // 2], "uint8")
            sc = T.alloc_shared([block_n, block_k // 32], "uint8")
            acc_g = T.alloc_fragment([block_n, block_m], "float32")
            acc_u = T.alloc_fragment([block_n, block_m], "float32")
            T.copy(X[0, 0], xs)
            T.clear(acc_g)
            T.clear(acc_u)
            for ko in T.Pipelined(K // block_k, num_stages=stages):
                T.copy(WB[e, bn * block_n, ko * (block_k // 2)], wb)
                T.copy(SC[e, bn * block_n, ko * (block_k // 32)], sc)
                for i, j in T.Parallel(block_n, block_k // 2):
                    byte = wb[i, j]
                    for t in T.serial(2):
                        nib = (byte >> (t * 4)) & 15
                        e2 = (nib >> 1) & 3
                        m2 = nib & 1
                        v = T.if_then_else(
                            e2 == 0,
                            T.cast(m2, "float32") * 0.5,
                            (1.0 + 0.5 * T.cast(m2, "float32"))
                            * T.exp2(T.cast(e2, "float32") - 1.0),
                        )
                        wd[i, j * 2 + t] = T.cast(
                            T.if_then_else((nib >> 3) & 1 == 1, -v, v), "bfloat16")
                for i, j in T.Parallel(block_n, block_k // 32):
                    sfac = T.exp2(T.cast(sc[i, j], "float32") - 127.0)
                    for t in T.serial(32):
                        wd[i, j * 32 + t] = T.cast(
                            T.cast(wd[i, j * 32 + t], "float32") * sfac, "bfloat16")
                T.gemm(wd, xs, acc_g, transpose_B=True)
            # 第二半（up）需要重新算一遍权重块 → 上面被覆盖了，这里分开做
            for ko in T.Pipelined(K // block_k, num_stages=stages):
                T.copy(WB[e, bn * block_n + I, ko * (block_k // 2)], wb)
                T.copy(SC[e, bn * block_n + I, ko * (block_k // 32)], sc)
                for i, j in T.Parallel(block_n, block_k // 2):
                    byte = wb[i, j]
                    for t in T.serial(2):
                        nib = (byte >> (t * 4)) & 15
                        e2 = (nib >> 1) & 3
                        m2 = nib & 1
                        v = T.if_then_else(
                            e2 == 0,
                            T.cast(m2, "float32") * 0.5,
                            (1.0 + 0.5 * T.cast(m2, "float32"))
                            * T.exp2(T.cast(e2, "float32") - 1.0),
                        )
                        wd[i, j * 2 + t] = T.cast(
                            T.if_then_else((nib >> 3) & 1 == 1, -v, v), "bfloat16")
                for i, j in T.Parallel(block_n, block_k // 32):
                    sfac = T.exp2(T.cast(sc[i, j], "float32") - 127.0)
                    for t in T.serial(32):
                        wd[i, j * 32 + t] = T.cast(
                            T.cast(wd[i, j * 32 + t], "float32") * sfac, "bfloat16")
                T.gemm(wd, xs, acc_u, transpose_B=True)
            for i in T.Parallel(block_n):
                g = acc_g[i, 0]
                u = acc_u[i, 0]
                ACT[slot, bn * block_n + i] = T.cast(g / (1.0 + T.exp(-g)) * u, "bfloat16")

    return kernel


def dequant_ref(wb, sc):
    """[N, K/2] uint8 + [N, K/32] e8m0 → [N, K] float32 参考反量化。"""
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0,
         -4.0, -6.0], dtype=torch.float32)
    lo = (wb & 0xF).long()
    hi = ((wb >> 4) & 0xF).long()
    vals = torch.empty(wb.shape[0], wb.shape[1] * 2, dtype=torch.float32, device=wb.device)
    vals[:, 0::2] = lut[lo]
    vals[:, 1::2] = lut[hi]
    s = torch.exp2(sc.float() - 127.0).repeat_interleave(32, dim=1)
    return vals * s


torch.musa.set_device(0)
torch.manual_seed(0)
dev = "musa"
wb = torch.randint(0, 256, (E, 2 * I, K // 2), dtype=torch.uint8, device=dev)
sc = torch.randint(120, 130, (E, 2 * I, K // 32), dtype=torch.uint8, device=dev)
ids = torch.randint(0, E, (4,), dtype=torch.int32, device=dev)
x = torch.randn(1, K, dtype=torch.bfloat16, device=dev)
xp = torch.zeros(BLOCK_M, K, dtype=torch.bfloat16, device=dev)
xp[0] = x[0]
act = torch.zeros(4, I, dtype=torch.bfloat16, device=dev)

kern = tl_moe_gu()
kern(xp, wb, sc, ids, act)
torch.musa.synchronize()

# 参考
w13 = dequant_ref(wb.reshape(-1, K // 2), sc.reshape(-1, K // 32)).reshape(E, 2 * I, K)
ref = torch.zeros(4, I, dtype=torch.float32, device=dev)
for s in range(4):
    w = w13[ids[s].item()].float()
    g = w[:I] @ x[0].float()
    u = w[I:] @ x[0].float()
    ref[s] = torch.nn.functional.silu(g) * u
d = (act.float() - ref).abs()
print(f"act max|diff|={d.max().item():.5f}  rel={(d.max()/ref.abs().max().clamp(min=1e-6)).item():.3e}")

# 计时：eager 200 次（GPU 工作足够大）
st = torch.musa.current_stream()
for _ in range(10):
    kern(xp, wb, sc, ids, act)
torch.musa.synchronize()
e0, e1 = torch.musa.Event(True), torch.musa.Event(True)
e0.record()
for _ in range(200):
    kern(xp, wb, sc, ids, act)
e1.record()
torch.musa.synchronize()
us = e0.elapsed_time(e1) / 200 * 1000
nb = 4 * (2 * I * K // 2 + 2 * I * K // 32)
print(f"TileLang gu: {us:.1f} µs -> {nb/(us*1e-6)/1e9:.1f} GB/s (4 slots, 2I={2*I}, K={K})")
