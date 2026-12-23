"""独立验证 BM=1 的 MXFP4 MoE 是否可用（不经服务）。"""
import torch
from sglang.kernels.ops.moe.fused_moe_triton_kernels import (
    fused_moe_kernel_gptq_awq,
)

dev = "musa"
E, N, K, M, TOPK = 512, 1280, 2560, 1, 10
torch.manual_seed(0)

# 与模型一致的布局：w13 (E, K/2, N/2) uint8（打包 4bit），scale (E, K/32, N/2) uint8
B = torch.randint(0, 256, (E, K // 2, N // 2), device=dev, dtype=torch.uint8)
S = torch.full((E, K // 32, N // 2), 127, device=dev, dtype=torch.uint8)
A = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
topk_weights = torch.softmax(torch.randn(M, TOPK, device=dev), -1)
topk_ids = torch.randperm(E, device=dev)[:TOPK].unsqueeze(0).int().contiguous()

EM = M * TOPK
sorted_ids = torch.arange(EM, device=dev, dtype=torch.int32)
expert_ids = torch.arange(EM // 16, device=dev, dtype=torch.int32) % E
ntok_post = torch.tensor([EM], device=dev, dtype=torch.int32)
C = torch.zeros(M, TOPK, N, device=dev, dtype=torch.bfloat16)
LUT = torch.zeros(16, dtype=torch.float32, device=dev)

for bm in (16, 8, 4, 2, 1):
    try:
        grid = (EM // bm * (N // 32), 1)
        fused_moe_kernel_gptq_awq[grid](
            A, B, C, S, None, LUT,
            topk_weights, sorted_ids, expert_ids, ntok_post,
            N, K, EM, EM,
            A.stride(0), A.stride(1),
            B.stride(0), B.stride(2), B.stride(1),
            C.stride(-2), C.stride(-1),
            S.stride(0), S.stride(2), S.stride(1),
            0, 0, 0,
            group_size=32,
            MUL_ROUTED_WEIGHT=False,
            top_k=TOPK,
            compute_type=torch.bfloat16,
            has_zp=False,
            use_int4_w4a16=False,
            use_mxfp4_w4a16=True,
            use_int8_w8a16=False,
            even_Ks=True,
            filter_expert=False,
            SPLIT_K=1,
            BLOCK_SIZE_M=bm, BLOCK_SIZE_N=32, BLOCK_SIZE_K=64, GROUP_SIZE_M=1,
            num_warps=4, num_stages=2,
        )
        torch.musa.synchronize()
        print(f"BM={bm}: OK  sum={C.float().abs().sum().item():.4f}", flush=True)
    except Exception as e:
        print(f"BM={bm}: FAIL {type(e).__name__}: {str(e)[:90]}", flush=True)
