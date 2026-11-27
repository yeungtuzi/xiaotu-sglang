"""最小复现：长上下文下的 sparse MLA（decode/prefill 内核）是否越界。

直接调用 fork 的 flash_mla_sparse_fwd_musa（vLLM 可移植 Triton 稀疏 MLA），
构造 N=40960 的 KV、topk=512 的索引，检查是否 illegal access / 结果是否合理。
"""
import sys, time
sys.path.insert(0, "/h/shim")
import torch

from sglang.kernels.ops.attention.dsv4.qfnmx_musa_ops import flash_mla_sparse_fwd_musa

dev = "musa"
T = int(sys.argv[1]) if len(sys.argv) > 1 else 8192
N = int(sys.argv[2]) if len(sys.argv) > 2 else 40960
H = 128
D = 512 + 64
TOPK = 512

torch.manual_seed(0)
q = torch.randn(T, H, D, dtype=torch.bfloat16, device=dev) * 0.1
kv = torch.randn(N, D, dtype=torch.bfloat16, device=dev) * 0.1
idx = torch.randint(0, N, (T, 1, TOPK), dtype=torch.int32, device=dev)
tl = torch.full((T,), TOPK, dtype=torch.int32, device=dev)

try:
    t0 = time.perf_counter()
    out, _, _ = flash_mla_sparse_fwd_musa(q, kv, idx, sm_scale=0.04, d_v=D, topk_length=tl)
    torch.musa.synchronize()
    dt = (time.perf_counter() - t0) * 1000
    print(f"T={T} N={N} topk={TOPK}: ok {dt:.0f}ms out={tuple(out.shape)} "
          f"finite={bool(torch.isfinite(out).all())} absmax={float(out.abs().max()):.4f}", flush=True)
except Exception as e:  # noqa: BLE001
    print(f"T={T} N={N} topk={TOPK}: FAILED {type(e).__name__}: {e}", flush=True)
