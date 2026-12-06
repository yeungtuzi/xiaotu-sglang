#!/usr/bin/env python3
"""Unit accuracy, MUSA Graph, and L2-cold latency sweep for MP31 Direct Paged Sparse GQA (BF16/FP8)."""
from __future__ import annotations

import time
import torch
import torch.nn.functional as F

from sglang.srt.layers.s5000_qwen4_opt import mp31_qsa_paged_sparse_decode
from sglang.srt.layers.attention.qsa.sparse_attn import (
    qwen_sparse_fa2_cu_seqlens_triton,
    qwen_sparse_kv_extraction_compact_triton,
    sparse_gqa_packed_decode_triton,
)


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(1, -1)
    bf = b.float().reshape(1, -1)
    return float(F.cosine_similarity(af, bf).item())


_L2_FLUSH = None


def flush_l2(device: torch.device) -> None:
    global _L2_FLUSH
    if _L2_FLUSH is None or _L2_FLUSH.device != device:
        _L2_FLUSH = torch.empty(128 * 1024 * 1024 // 4, dtype=torch.float32, device=device)
    _L2_FLUSH.zero_()


def bench_cold_us(fn, device: torch.device, iters: int = 20, warmup: int = 4) -> float:
    for _ in range(warmup):
        fn()
    torch.musa.synchronize(device)
    dts = []
    for _ in range(iters):
        flush_l2(device)
        torch.musa.synchronize(device)
        t0 = time.perf_counter()
        fn()
        torch.musa.synchronize(device)
        dts.append((time.perf_counter() - t0) * 1e6)
    dts.sort()
    return float(sum(dts[: max(1, len(dts) // 2)]) / max(1, len(dts) // 2))


def pytorch_ref_qsa(
    q: torch.Tensor,
    k_bf16: torch.Tensor,
    v_bf16: torch.Tensor,
    req_to_token: torch.Tensor,
    req_idx: torch.Tensor,
    topk_idx: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    B, H_q, D = q.shape
    H_kv = k_bf16.shape[1]
    G = H_q // H_kv
    out = torch.empty((B, H_q, D), dtype=q.dtype, device=q.device)
    for b in range(B):
        sl = int(seq_lens[b].item())
        ri = int(req_idx[b].item())
        pos = topk_idx[b].long()
        valid = (pos >= 0) & (pos < sl)
        safe_pos = pos.clamp(min=0, max=max(0, sl - 1))
        slots = req_to_token[ri, safe_pos].long()
        k_tok = k_bf16[slots].unsqueeze(2).expand(-1, H_kv, G, D).reshape(-1, H_q, D).float()
        v_tok = v_bf16[slots].unsqueeze(2).expand(-1, H_kv, G, D).reshape(-1, H_q, D).float()
        scores = torch.einsum("hd,nhd->hn", q[b].float() * scale, k_tok)
        scores = scores.masked_fill(~valid.unsqueeze(0), -float("inf"))
        probs = torch.softmax(scores, dim=-1).nan_to_num(0.0)
        out[b] = torch.einsum("hn,nhd->hd", probs, v_tok).to(q.dtype)
    return out.reshape(B, H_q * D)


def packed_triton_baseline(
    q: torch.Tensor,
    k_bf16: torch.Tensor,
    v_bf16: torch.Tensor,
    req_to_token: torch.Tensor,
    req_idx: torch.Tensor,
    topk_idx: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    B = q.shape[0]
    topk = topk_idx.shape[1]
    H_kv, D = k_bf16.shape[1], k_bf16.shape[2]
    vc = torch.empty(B, dtype=torch.int32, device=q.device)
    cu_k = torch.empty(B + 1, dtype=torch.int32, device=q.device)
    cu_q = torch.arange(B + 1, dtype=torch.int32, device=q.device)
    qwen_sparse_fa2_cu_seqlens_triton(seq_lens, topk_idx, vc, cu_k, B, topk)
    pk = torch.empty((B * topk, H_kv, D), dtype=torch.bfloat16, device=q.device)
    pv = torch.empty((B * topk, H_kv, D), dtype=torch.bfloat16, device=q.device)
    qwen_sparse_kv_extraction_compact_triton(
        k_bf16, v_bf16, req_to_token, req_idx, topk_idx, seq_lens, cu_k, pk, pv, B, topk
    )
    rel = torch.arange(topk, dtype=torch.int32, device=q.device).expand(B, -1)
    rel = rel.masked_fill(rel >= vc[:, None], -1).contiguous()
    return sparse_gqa_packed_decode_triton(q, pk, pv, rel, cu_q, cu_k, vc, scale).reshape(B, -1)


def main() -> None:
    torch.manual_seed(42)
    dev = torch.device("musa:0")
    H_q, H_kv, D = 16, 2, 256
    slen, topk = 4096, 2048
    max_slots = 64 * slen + 256
    scale = D ** -0.5

    # Allocate contiguous paged pool + non-contiguous permutation for indirect lookup stress test
    k_pool = torch.randn((max_slots, H_kv, D), dtype=torch.bfloat16, device=dev) * 0.25
    v_pool = torch.randn((max_slots, H_kv, D), dtype=torch.bfloat16, device=dev) * 0.25
    req_to_token = torch.empty((64, slen), dtype=torch.int32, device=dev)
    perm = torch.randperm(max_slots - 64, dtype=torch.int32, device=dev) + 1
    req_to_token.copy_(perm[: 64 * slen].view(64, slen))

    k_fp8_pools = {
        "fp8_e4m3": (k_pool.to(torch.float8_e4m3fn), v_pool.to(torch.float8_e4m3fn)),
        "fp8_e5m2": (k_pool.to(torch.float8_e5m2), v_pool.to(torch.float8_e5m2)),
    }
    k_deq_pools = {
        tag: (kf.to(torch.bfloat16), vf.to(torch.bfloat16))
        for tag, (kf, vf) in k_fp8_pools.items()
    }

    print("=== MP31 DIRECT PAGED SPARSE GQA UNIT & L2-COLD BENCH (slen=4096, topk=2048) ===", flush=True)
    for B in (1, 4, 8, 16, 32, 64):
        q = torch.randn((B, H_q, D), dtype=torch.bfloat16, device=dev) * 0.25
        req_idx = torch.arange(B, dtype=torch.int32, device=dev)
        seq_lens = torch.full((B,), slen, dtype=torch.int32, device=dev)
        topk_idx = torch.stack([torch.randperm(slen, dtype=torch.int32, device=dev)[:topk] for _ in range(B)], dim=0).contiguous()

        # Inject some -1 invalid positions on last batch element to validate mask logic
        topk_idx[-1, -17:] = -1

        out_tc_bf16 = mp31_qsa_paged_sparse_decode(q, k_pool, v_pool, req_to_token, req_idx, topk_idx, seq_lens, scale)
        if B <= 16:
            ref_exact = pytorch_ref_qsa(q, k_pool, v_pool, req_to_token, req_idx, topk_idx, seq_lens, scale)
        else:
            ref_exact = mp31_qsa_paged_sparse_decode(q, k_pool, v_pool, req_to_token, req_idx, topk_idx, seq_lens, scale, backend="mu")
        c_bf16 = cos_sim(out_tc_bf16, ref_exact)
        d_bf16 = float((out_tc_bf16.float() - ref_exact.float()).abs().max().item())
        assert c_bf16 >= 0.99999 and d_bf16 < 2e-2, f"BF16 fail B={B} cos={c_bf16} diff={d_bf16}"

        t_old = bench_cold_us(lambda: packed_triton_baseline(q, k_pool, v_pool, req_to_token, req_idx, topk_idx, seq_lens, scale), dev)
        t_tc_bf16 = bench_cold_us(lambda: mp31_qsa_paged_sparse_decode(q, k_pool, v_pool, req_to_token, req_idx, topk_idx, seq_lens, scale), dev)
        mu_str = ""
        if B in (1, 4, 8):
            t_mu_bf16 = bench_cold_us(lambda: mp31_qsa_paged_sparse_decode(q, k_pool, v_pool, req_to_token, req_idx, topk_idx, seq_lens, scale, backend="mu"), dev)
            mu_str = f" mu={t_mu_bf16:.1f}us"
        print(
            f"  [BF16 B={B:2d}] cos={c_bf16:.6f} max_diff={d_bf16:.5f} | packed={t_old:.1f}us{mu_str} vs triton_tc={t_tc_bf16:.1f}us ({t_old/t_tc_bf16:.2f}x)",
            flush=True,
        )

        for tag in ("fp8_e4m3", "fp8_e5m2"):
            k_fp8, v_fp8 = k_fp8_pools[tag]
            k_deq, v_deq = k_deq_pools[tag]
            ref_deq = mp31_qsa_paged_sparse_decode(
                q, k_deq, v_deq, req_to_token, req_idx, topk_idx, seq_lens, scale, block_n=32
            )
            out_fp8 = mp31_qsa_paged_sparse_decode(q, k_fp8, v_fp8, req_to_token, req_idx, topk_idx, seq_lens, scale)
            c_deq = cos_sim(out_fp8, ref_deq)
            d_deq = float((out_fp8.float() - ref_deq.float()).abs().max().item())
            assert c_deq >= 0.999999 and d_deq < 1e-4, f"{tag} vs deq fail B={B} cos={c_deq} diff={d_deq}"
            pt_str = ""
            if B <= 16:
                ref_pt_fp8 = pytorch_ref_qsa(q, k_deq, v_deq, req_to_token, req_idx, topk_idx, seq_lens, scale)
                c_pt = cos_sim(out_fp8, ref_pt_fp8)
                assert c_pt >= 0.99999, f"{tag} vs pt fail B={B} cos={c_pt}"
                pt_str = f" (vs_pt={c_pt:.6f})"

            t_tc_fp8 = bench_cold_us(lambda: mp31_qsa_paged_sparse_decode(q, k_fp8, v_fp8, req_to_token, req_idx, topk_idx, seq_lens, scale), dev)
            mu_f_str = ""
            if B in (1, 4, 8):
                t_mu_fp8 = bench_cold_us(lambda: mp31_qsa_paged_sparse_decode(q, k_fp8, v_fp8, req_to_token, req_idx, topk_idx, seq_lens, scale, backend="mu"), dev)
                mu_f_str = f" mu={t_mu_fp8:.1f}us"

            # MUSA Graph capture+replay check (warmed once outside capture)
            y_e = mp31_qsa_paged_sparse_decode(q, k_fp8, v_fp8, req_to_token, req_idx, topk_idx, seq_lens, scale).clone()
            torch.musa.synchronize(dev)
            g = torch.musa.MUSAGraph()
            with torch.musa.graph(g):
                y_g = mp31_qsa_paged_sparse_decode(q, k_fp8, v_fp8, req_to_token, req_idx, topk_idx, seq_lens, scale)
            g.replay()
            torch.musa.synchronize(dev)
            assert float((y_g - y_e).abs().max().item()) == 0.0
            print(
                f"    [{tag} B={B:2d}] cos_vs_deq={c_deq:.6f} max_diff={d_deq:.5f}{pt_str} "
                f"|{mu_f_str} triton_tc={t_tc_fp8:.1f}us (vs packed={t_old/t_tc_fp8:.2f}x) | graph=EXACT",
                flush=True,
            )

    print("ALL MP31 QSA UNIT + FP8 + GRAPH TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
