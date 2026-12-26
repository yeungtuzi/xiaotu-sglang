"""Comprehensive zero-GPU unit tests for A100 TieredSparseKV (DS41F 4x1M & Qwen4 8x1M).

Tests run cleanly with CUDA_VISIBLE_DEVICES="" using the exact CPU reference paths
and the compiled C++ OpenMP cpu_tiered_kv_gather extension (when available).
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import tiered_sparse_kv as tsk  # noqa: E402


# ---------------------------------------------------------------------------
# Test 1: DS41F Logical/Hot/Host Parity, DSPARK 6-tok Verify Dedup & CLOCK
# ---------------------------------------------------------------------------


def test_dsv4_clock_dspark_verify_parity_and_no_self_evict():
    torch.manual_seed(42)
    logical_full = 16384
    ratio = 2
    logical_slots = logical_full // ratio  # 8192
    hot_slots = 2560  # > 16x128=2048 unique batch tokens, still >3x smaller than logical -> heavy eviction stress!
    page_size = 256

    mgr = tsk.TieredDSV4KVManager(
        sources_by_ratio={2: [2, 8, 14], 1: [20]},
        full_logical_size=logical_full,
        gpu_hot_full_tokens=hot_slots * ratio,
        page_size=page_size,
        device="cpu",
        cpu_threads=4,
    )
    pool, local_id = mgr.get_ratio_pool(2)
    assert pool.logical_size == logical_slots
    assert pool.hot_size == hot_slots

    # Populate authoritative dense reference for all logical slots [1..logical_slots-1]
    ref_val = torch.randint(0, 256, (logical_slots, tsk.DSV4_VALUE_BYTES), dtype=torch.uint8)
    ref_sc = torch.randint(0, 256, (logical_slots, tsk.DSV4_SCALE_BYTES), dtype=torch.uint8)
    loc_all = torch.arange(1, logical_slots, dtype=torch.int32)
    pool.write_pack(local_id, loc_all, ref_val[1:], ref_sc[1:], is_prefill=True)

    # Simulate 5 decode verify steps of DSPARK bs=16 x 6 tokens/req = 96 rows, K=128
    # with heavy overlap inside each batch (sharing 85%+ indices across verify tokens)
    # and across steps.
    for step in range(5):
        base_idx = torch.randint(1, logical_slots, (16, 128), dtype=torch.int32)
        # Repeat each request's topk 6 times with small perturbations (simulating verify)
        rows = []
        for b in range(16):
            for v in range(6):
                r = base_idx[b].clone()
                if v > 0:
                    # 10% new indices per verify token
                    chg = torch.randperm(128)[:12]
                    r[chg] = torch.randint(1, logical_slots, (12,), dtype=torch.int32)
                rows.append(r)
        logical_batch = torch.stack(rows, dim=0)  # [96, 128]
        # Pad last 16 rows and mask via num_real_rows=80 (CUDA Graph padding test)
        logical_batch[80:] = torch.randint(1, logical_slots, (16, 128), dtype=torch.int32)

        hot_kv_u8, out_hot = pool.resolve_and_swap_decode(
            local_id, logical_batch, num_real_rows=80
        )
        # Verify padded rows are strictly -1
        assert (out_hot[80:] == -1).all(), "padded rows must map to -1"

        # Verify bit-exact parity for every active row & column (zero self-eviction!)
        val_view = hot_kv_u8[:, : pool.hot_page_size * tsk.DSV4_VALUE_BYTES].view(
            pool.num_hot_pages, pool.hot_page_size, tsk.DSV4_VALUE_BYTES
        )
        sc_view = hot_kv_u8[:, pool.hot_page_size * tsk.DSV4_VALUE_BYTES :].view(
            pool.num_hot_pages, pool.hot_page_size, tsk.DSV4_SCALE_BYTES
        )
        active_log = logical_batch[:80].reshape(-1).long()
        active_hot = out_hot[:80].reshape(-1).long()
        assert (active_hot >= 1).all(), "all active valid tokens must resolve to hot slot >= 1"

        hp = active_hot // pool.hot_page_size
        hi = active_hot % pool.hot_page_size
        got_val = val_view[hp, hi]
        got_sc = sc_view[hp, hi]
        assert torch.equal(got_val, ref_val[active_log]), f"step {step}: value mismatch"
        assert torch.equal(got_sc, ref_sc[active_log]), f"step {step}: scale mismatch"

        # Dedup check: misses must never exceed unique tokens in active batch
        table = pool.slot_tables[local_id]
        uniq_cnt = int(torch.unique(active_log).numel())
        assert int(table.miss_count[0].item()) <= uniq_cnt

    # Short-sequence fast path: re-running exact same batch gives 0 misses!
    _, out_hot_repeat = pool.resolve_and_swap_decode(local_id, logical_batch, num_real_rows=80)
    assert int(pool.slot_tables[local_id].miss_count[0].item()) == 0
    assert (out_hot_repeat[:80] >= 1).all()

    # Invalidation test: free some logical slots and confirm they clear from logical_to_hot
    freed = torch.unique(logical_batch[:16].reshape(-1)).to(torch.int32)
    pool.invalidate_logical_slots(freed)
    assert (pool.slot_tables[local_id].logical_to_hot[freed.long()] == -1).all()

    # 3D [B=16, S_q=5, K=128] + topk_lengths masking garbage tail indices (9999999)
    # Share base indices across the 5 verify tokens per request (<= 16x128=2048 unique < hot_slots=2560).
    base_3d = torch.randint(1, logical_slots, (16, 128), dtype=torch.int32)
    idx_3d = torch.full((16, 5, 128), 9999999, dtype=torch.int32)
    tk_len = torch.randint(16, 128, (16, 5), dtype=torch.int32)
    for b in range(16):
        for s in range(5):
            klen = int(tk_len[b, s].item())
            idx_3d[b, s, :klen] = base_3d[b, :klen]
    hot_kv_3d, out_3d = pool.resolve_and_swap_decode(local_id, idx_3d, topk_lengths=tk_len)
    assert out_3d.shape == (16, 5, 128)
    val_v = hot_kv_3d[:, : pool.hot_page_size * tsk.DSV4_VALUE_BYTES].view(
        pool.num_hot_pages, pool.hot_page_size, tsk.DSV4_VALUE_BYTES
    )
    sc_v = hot_kv_3d[:, pool.hot_page_size * tsk.DSV4_VALUE_BYTES : pool.hot_payload_bytes].view(
        pool.num_hot_pages, pool.hot_page_size, tsk.DSV4_SCALE_BYTES
    )
    col = torch.arange(128, dtype=torch.int32).view(1, 1, 128)
    act_mask = col < tk_len.unsqueeze(-1)
    assert (out_3d[~act_mask] == -1).all(), "tail beyond topk_lengths must be masked to -1"
    a_log = idx_3d[act_mask].long()
    a_hot = out_3d[act_mask].long()
    assert (a_hot >= 1).all()
    assert torch.equal(val_v[a_hot // pool.hot_page_size, a_hot % pool.hot_page_size], ref_val[a_log])
    assert torch.equal(sc_v[a_hot // pool.hot_page_size, a_hot % pool.hot_page_size], ref_sc[a_log])


# ---------------------------------------------------------------------------
# Test 2: DS41F Prefill Cold Gather Parity (mix of hot + evicted cold tokens)
# ---------------------------------------------------------------------------


def test_dsv4_prefill_gather_mixed_hot_cold_bit_exact():
    torch.manual_seed(7)
    mgr = tsk.TieredDSV4KVManager(
        sources_by_ratio={2: [2], 1: [20]},
        full_logical_size=4096,
        gpu_hot_full_tokens=512,
        page_size=256,
        device="cpu",
        cpu_threads=4,
    )
    pool, local_id = mgr.get_ratio_pool(20)  # layer 20 has ratio=1 -> logical=4096, hot=512
    ref_val = torch.randint(0, 256, (4096, tsk.DSV4_VALUE_BYTES), dtype=torch.uint8)
    ref_sc = torch.randint(0, 256, (4096, tsk.DSV4_SCALE_BYTES), dtype=torch.uint8)
    locs = torch.arange(1, 4096, dtype=torch.int32)
    pool.write_pack(local_id, locs, ref_val[1:], ref_sc[1:], is_prefill=True)

    # Query mix of cold early tokens, hot tail tokens, and invalid -1 padding
    query_ids = torch.cat([
        torch.arange(1, 300, dtype=torch.int32),
        torch.tensor([-1, -1], dtype=torch.int32),
        torch.arange(3900, 4096, dtype=torch.int32),
    ])
    got_val, got_sc = pool.gather_prefill_raw_v4(local_id, query_ids)
    valid = query_ids >= 0
    assert torch.equal(got_val[valid], ref_val[query_ids[valid].long()])
    assert torch.equal(got_sc[valid], ref_sc[query_ids[valid].long()])
    assert (got_val[~valid] == 0).all()
    assert (got_sc[~valid] == 0).all()
    assert pool.slot_tables[local_id].telemetry.prefill_cold_bytes > 0

    # Also verify external GPU hot-buffer aliasing with KVLayout.V4 576B-padded pages
    # (ratio=1 page_size=256 -> 149760 B, ratio=2 page_size=128 -> 74880 B) + write_fused
    padded_p256 = ((256 * tsk.DSV4_PAYLOAD_BYTES + 575) // 576) * 576
    assert padded_p256 == 149760
    ext_hot = [torch.full((2, padded_p256), 0xEE, dtype=torch.uint8)]
    mgr_ext = tsk.TieredDSV4KVManager(
        sources_by_ratio={1: [20]},
        full_logical_size=1024,
        gpu_hot_full_tokens=512,
        page_size=256,
        device="cpu",
        cpu_threads=4,
        external_hot_kv_by_ratio={1: ext_hot},
        layer_to_ratio_local={20: (1, 0), 21: (1, 0), 39: (1, 0)},
    )
    pool_ext, lid_ext = mgr_ext.get_ratio_pool(20)
    assert mgr_ext.handles_layer(21) and mgr_ext.handles_layer(39)
    assert mgr_ext.get_ratio_pool(21) == (pool_ext, 0)
    assert mgr_ext.get_ratio_pool(39) == (pool_ext, 0)
    assert pool_ext.hot_kv_u8[lid_ext].data_ptr() == ext_hot[0].data_ptr()
    assert pool_ext.hot_page_bytes == padded_p256
    src_val = torch.randint(0, 256, (700, tsk.DSV4_VALUE_BYTES), dtype=torch.uint8)
    src_sc = torch.randint(0, 256, (700, tsk.DSV4_SCALE_BYTES), dtype=torch.uint8)
    wloc = torch.arange(1, 701, dtype=torch.int32)
    # Include dummy 0 and -1 sentinels to ensure slot 0 is never allocated as a real hot slot.
    wloc_with_dummy = torch.cat([torch.tensor([0, -1], dtype=torch.int32), wloc])
    k_with_dummy = torch.cat([
        torch.zeros((2, tsk.DSV4_PAYLOAD_BYTES), dtype=torch.uint8),
        torch.cat([src_val, src_sc], dim=-1),
    ], dim=0)

    def _fused_store(hot_ids, sub_k, _sub_f):
        assert (hot_ids >= 0).all(), "fused_store_fn must never receive negative hot_ids"
        pool_ext._scatter_gpu_v4_paged(lid_ext, hot_ids, sub_k[:, :tsk.DSV4_VALUE_BYTES], sub_k[:, tsk.DSV4_VALUE_BYTES:])

    pool_ext.write_fused(lid_ext, wloc_with_dummy, k_with_dummy, _fused_store, is_prefill=True)
    assert int(pool_ext.slot_tables[lid_ext].logical_to_hot[0].item()) == -1
    gv, gs = pool_ext.gather_prefill_raw_v4(lid_ext, wloc)
    assert torch.equal(gv, src_val) and torch.equal(gs, src_sc)


# ---------------------------------------------------------------------------
# Test 3: Qwen4 QSA 4-Token Block CLOCK & NEXTN Verify (bs=8 x 4)
# ---------------------------------------------------------------------------


def test_qsa_4tok_block_clock_and_nextn_verify_parity():
    torch.manual_seed(123)
    logical_tokens = 32768
    hot_tokens = 4096  # 1024 blocks vs 8192 logical blocks
    mgr = tsk.TieredQSAKVManager(
        num_layers=2,
        logical_tokens=logical_tokens,
        gpu_hot_tokens=hot_tokens,
        num_kv_heads=2,
        head_dim=256,
        elem_bytes=1,
        device="cpu",
        cpu_threads=4,
    )

    ref_k = torch.randint(0, 256, (logical_tokens, 2, 256), dtype=torch.uint8)
    ref_v = torch.randint(0, 256, (logical_tokens, 2, 256), dtype=torch.uint8)
    all_locs = torch.arange(4, logical_tokens, dtype=torch.int32)
    mgr.write_kv(0, all_locs, ref_k[4:], ref_v[4:], is_prefill=True)

    # Build req_to_token for 8 requests, each 4092 tokens long (disjoint logical regions)
    req_to_token = torch.full((8, 4096), -1, dtype=torch.int32)
    seq_lens_req = torch.full((8,), 4092, dtype=torch.int32)
    for b in range(8):
        req_to_token[b, :4092] = torch.arange(4 + b * 4092, 4 + (b + 1) * 4092, dtype=torch.int32)

    # NEXTN verify: 8 reqs x 4 rows = 32 rows, selecting 256 tokens each (64 blocks x 4)
    # Use block-aligned positions (so all 4 tokens of each selected block are checked!)
    for step in range(4):
        rows_pos = []
        rows_req = []
        rows_sl = []
        for b in range(8):
            blks = torch.randint(0, 1020, (64,), dtype=torch.int32)
            base_pos = (blks.unsqueeze(-1) * 4 + torch.arange(4, dtype=torch.int32)).reshape(-1)
            for v in range(4):
                rows_pos.append(base_pos.clone())
                rows_req.append(b)
                rows_sl.append(4092)
        topk_pos = torch.stack(rows_pos, dim=0)  # [32, 256]
        req_idx = torch.tensor(rows_req, dtype=torch.int32)
        sl = torch.tensor(rows_sl, dtype=torch.int32)

        hot_k, hot_v, hot_tok_slots = mgr.resolve_and_swap_decode(
            0, req_to_token, req_idx, topk_pos, sl, num_real_rows=28
        )
        assert (hot_tok_slots[28:] == -1).all()
        for r in range(28):
            b = int(req_idx[r].item())
            l_toks = req_to_token[b, topk_pos[r].long()].long()
            h_toks = hot_tok_slots[r].long()
            assert (h_toks >= 4).all()
            assert torch.equal(hot_k[h_toks], ref_k[l_toks]), f"step {step} row {r}: K mismatch"
            assert torch.equal(hot_v[h_toks], ref_v[l_toks]), f"step {step} row {r}: V mismatch"

    # Repeat same batch -> 0 misses!
    mgr.resolve_and_swap_decode(0, req_to_token, req_idx, topk_pos, sl, num_real_rows=28)
    assert int(mgr.slot_tables[0].miss_count[0].item()) == 0

    # Partial-block eviction + subsequent token write consistency check (no stale victim bytes!)
    blk_id = 500
    tok0 = torch.tensor([blk_id * 4 + 0], dtype=torch.int32)
    tok1 = torch.tensor([blk_id * 4 + 1], dtype=torch.int32)
    k0 = torch.randint(1, 255, (1, 2, 256), dtype=torch.uint8)
    v0 = torch.randint(1, 255, (1, 2, 256), dtype=torch.uint8)
    k1 = torch.randint(1, 255, (1, 2, 256), dtype=torch.uint8)
    v1 = torch.randint(1, 255, (1, 2, 256), dtype=torch.uint8)
    mgr.write_kv(0, tok0, k0, v0, is_prefill=False)
    # Force-evict block 500 from hot pool and poison the victim hot slot with 0xAB
    old_h = int(mgr.slot_tables[0].logical_to_hot[blk_id].item())
    mgr.invalidate_logical_tokens(tok0)
    if old_h >= 1:
        mgr.hot_k_u8[0].view(mgr.hot_blocks, 4, 2, 256)[old_h].fill_(0xAB)
        mgr.hot_v_u8[0].view(mgr.hot_blocks, 4, 2, 256)[old_h].fill_(0xCD)
    # Write offset 1 of the now-cold block -> whole 4-token block MUST hydrate offset 0 first!
    hot_t1 = mgr.write_kv(0, tok1, k1, v1, is_prefill=False)
    hb_new = int(hot_t1[0].item()) >> 2
    hk_blk = mgr.hot_k_u8[0].view(mgr.hot_blocks, 4, 2, 256)
    hv_blk = mgr.hot_v_u8[0].view(mgr.hot_blocks, 4, 2, 256)
    assert torch.equal(hk_blk[hb_new, 0], k0[0]), "Partial-block write corrupted offset 0 K!"
    assert torch.equal(hv_blk[hb_new, 0], v0[0]), "Partial-block write corrupted offset 0 V!"
    assert torch.equal(hk_blk[hb_new, 1], k1[0]), "Partial-block write missed offset 1 K!"
    assert torch.equal(hv_blk[hb_new, 1], v1[0]), "Partial-block write missed offset 1 V!"

    # Verify external hot K/V aliasing (zero duplicate buffer allocation)
    ext_k = [torch.zeros((256, 2, 256), dtype=torch.float8_e4m3fn)]
    ext_v = [torch.zeros((256, 2, 256), dtype=torch.float8_e4m3fn)]
    mgr_ext = tsk.TieredQSAKVManager(
        num_layers=1,
        logical_tokens=1024,
        gpu_hot_tokens=256,
        num_kv_heads=2,
        head_dim=256,
        elem_bytes=1,
        device="cpu",
        cpu_threads=4,
        external_hot_k=ext_k,
        external_hot_v=ext_v,
    )
    assert mgr_ext.hot_k_u8[0].data_ptr() == ext_k[0].data_ptr()
    assert mgr_ext.hot_v_u8[0].data_ptr() == ext_v[0].data_ptr()


# ---------------------------------------------------------------------------
# Test 4: Qwen4 Chunked Prefill topk-Dedup & Sub-Chunk Attention Parity
# ---------------------------------------------------------------------------


def test_qsa_chunked_prefill_dedup_subchunk_attention_parity():
    torch.manual_seed(99)
    seq_len = 16384
    logical_tokens = 20480
    hot_tokens = 2048
    chunk_q = 64
    topk = 256

    mgr = tsk.TieredQSAKVManager(
        num_layers=1,
        logical_tokens=logical_tokens,
        gpu_hot_tokens=hot_tokens,
        num_kv_heads=2,
        head_dim=256,
        elem_bytes=1,
        device="cpu",
        cpu_threads=4,
    )
    # Create well-conditioned FP8 E4M3FN K/V
    k_fp8 = (torch.randn(logical_tokens, 2, 256) * 0.5).to(torch.float8_e4m3fn)
    v_fp8 = (torch.randn(logical_tokens, 2, 256) * 0.5).to(torch.float8_e4m3fn)
    locs = torch.arange(4, 4 + seq_len, dtype=torch.int32)
    mgr.write_kv(0, locs, k_fp8[4 : 4 + seq_len], v_fp8[4 : 4 + seq_len], is_prefill=True)

    req_to_token = torch.full((1, seq_len), -1, dtype=torch.int32)
    req_to_token[0, :] = locs

    q = torch.randn(chunk_q, 16, 256, dtype=torch.bfloat16) * 0.25
    # Each query attends to 256 sparse positions scattered across full 16K context (hot + cold)
    topk_pos = torch.randint(0, seq_len, (chunk_q, topk), dtype=torch.int32)
    # Inject some invalid -1 tail entries
    topk_pos[:, -8:] = -1
    scaling = 1.0 / math.sqrt(256)

    def sparse_attn_ref(q_t, k_t, v_t, idx_t):
        # q_t: [Q, 16, 256], k_t/v_t: [N, 2, 256], idx_t: [Q, K]
        Q, K = idx_t.shape
        out = torch.zeros_like(q_t, dtype=torch.float32)
        for r in range(Q):
            valid = idx_t[r] >= 0
            if not valid.any():
                continue
            ii = idx_t[r, valid].long()
            kr = k_t[ii].float().repeat_interleave(8, dim=1)  # [M, 16, 256]
            vr = v_t[ii].float().repeat_interleave(8, dim=1)
            scores = torch.einsum("hd,mhd->hm", q_t[r].float(), kr) * scaling
            probs = torch.softmax(scores, dim=-1)
            out[r] = torch.einsum("hm,mhd->hd", probs, vr)
        return out.to(torch.bfloat16)

    # Dense full-context reference
    k_dense = k_fp8[4 : 4 + seq_len].to(torch.bfloat16)
    v_dense = v_fp8[4 : 4 + seq_len].to(torch.bfloat16)
    ref_out = sparse_attn_ref(q, k_dense, v_dense, topk_pos)

    # Sub-chunked dedup path (force 2 sub-chunks of 32 queries)
    got_parts = []
    peak_gather_bytes = 0
    for s0 in range(0, chunk_q, 32):
        sub_topk = topk_pos[s0 : s0 + 32]
        k_pk, v_pk, rebased = mgr.gather_dedup_kv_for_prefill(
            0, req_to_token, 0, seq_len, sub_topk, torch.bfloat16, torch.float8_e4m3fn
        )
        # Bit-exact K/V gather verification before attention comparison
        valid_sub = sub_topk >= 0
        assert torch.equal(k_pk[rebased[valid_sub].long()], k_dense[sub_topk[valid_sub].long()]), "K gather mismatch"
        assert torch.equal(v_pk[rebased[valid_sub].long()], v_dense[sub_topk[valid_sub].long()]), "V gather mismatch"
        peak_gather_bytes = max(peak_gather_bytes, k_pk.nbytes + v_pk.nbytes)
        got_parts.append(sparse_attn_ref(q[s0 : s0 + 32], k_pk, v_pk, rebased))
    got_out = torch.cat(got_parts, dim=0)

    cos = torch.nn.functional.cosine_similarity(
        got_out.float().reshape(-1), ref_out.float().reshape(-1), dim=0
    ).item()
    max_diff = (got_out.float() - ref_out.float()).abs().max().item()
    assert cos >= 0.99995, f"cos too low: {cos}"
    assert max_diff <= 1e-2, f"max_diff too high: {max_diff}"
    # Verify gather buffer stayed strictly bounded (much smaller than dense 16K*2*256*2*2=32MB * scale)
    assert peak_gather_bytes < 128 * 1024 * 1024


# ---------------------------------------------------------------------------
# Test 5: QSA FP8 E4M3FN + FP16-Scale Indexer Recall at True 1M Context (256K blocks)
# ---------------------------------------------------------------------------


def test_qsa_fp8_indexer_recall_at_1m_context():
    torch.manual_seed(2026)
    num_blocks = 262144  # 1,048,576 tokens / compress_ratio 4
    heads = 4
    dim = 128
    batch = 4
    topk = 512

    # Simulate RMSNorm-distributed Q and compressed K vectors (with realistic heavy-tailed channel norms)
    ch_scale = torch.logspace(-0.8, 0.8, dim)
    q = torch.randn(batch, 1, heads, dim, dtype=torch.bfloat16) * ch_scale.view(1, 1, 1, -1).to(torch.bfloat16)
    k_bf16 = torch.randn(num_blocks, 1, dim, dtype=torch.bfloat16) * ch_scale.view(1, 1, -1).to(torch.bfloat16)
    # Inject 64 salient needle vectors with 5x magnitude per scale check
    needle_pos = torch.randint(0, num_blocks, (64,))
    k_bf16[needle_pos] *= 5.0

    # Quantize with per-vector FP16 scale
    k_u8, k_sc = tsk.quantize_qsa_compressed_k_fp8_ref(k_bf16)
    assert k_u8.dtype == torch.uint8 and k_sc.dtype == torch.float16
    k_deq = tsk.dequantize_qsa_compressed_k_fp8_ref(k_u8, k_sc, torch.float32)

    inv_scale = 1.0 / math.sqrt(dim)
    # BF16 reference logits
    ref_logits = torch.relu(
        torch.einsum("bhd,nd->bnh", q.squeeze(1).float(), k_bf16.squeeze(1).float())
    ).sum(dim=-1) * inv_scale
    # Scaled FP8 logits
    fp8_logits = torch.relu(
        torch.einsum("bhd,nd->bnh", q.squeeze(1).float(), k_deq.squeeze(1))
    ).sum(dim=-1) * inv_scale

    cos = torch.nn.functional.cosine_similarity(
        fp8_logits.reshape(-1), ref_logits.reshape(-1), dim=0
    ).item()
    ref_top = torch.topk(ref_logits, topk, dim=-1).indices
    fp8_top = torch.topk(fp8_logits, topk, dim=-1).indices
    ref_top64 = torch.topk(ref_logits, 64, dim=-1).indices
    needle_set = set(needle_pos.tolist())

    overlaps = []
    top64_recalls = []
    needle_ref_cnt = 0
    needle_ov_cnt = 0
    for b in range(batch):
        rset = set(ref_top[b].tolist())
        fset = set(fp8_top[b].tolist())
        r64 = set(ref_top64[b].tolist())
        overlaps.append(len(rset & fset) / float(topk))
        top64_recalls.append(len(r64 & fset) / 64.0)
        rn = rset & needle_set
        needle_ref_cnt += len(rn)
        needle_ov_cnt += len(rn & fset)
    mean_recall = sum(overlaps) / len(overlaps)
    mean_top64_in_512 = sum(top64_recalls) / len(top64_recalls)
    needle_overlap = (needle_ov_cnt / float(needle_ref_cnt)) if needle_ref_cnt > 0 else 1.0
    print(
        f"\n[QSA FP8+gs32 FP16s Indexer @1M] logit_cos={cos:.6f} "
        f"top512_recall={mean_recall*100:.2f}% top64_in_512={mean_top64_in_512*100:.2f}% "
        f"needle_overlap={needle_ov_cnt}/{needle_ref_cnt} ({needle_overlap*100:.2f}%)"
    )
    assert cos >= 0.9995, f"Expected logit cos >= 0.9995, got {cos}"
    assert mean_recall >= 0.96, f"Expected top-512 recall >= 96%, got {mean_recall*100:.2f}%"
    assert mean_top64_in_512 >= 0.995, f"Expected top64_in_512 >= 99.5%, got {mean_top64_in_512*100:.2f}%"
    assert needle_overlap >= 0.98, f"Expected needle_overlap >= 98%, got {needle_overlap*100:.2f}%"

    # Also test qsa_mqa_decode_fp8 CPU ref matches on smaller paged view
    ps = 64
    npages = 32
    k_u8_p = k_u8[: npages * ps].view(npages, ps, 1, dim)
    k_sc_p = k_sc[: npages * ps].view(npages, ps, 1, tsk.QSA_INDEXER_NUM_GROUPS)
    pt = torch.arange(npages, dtype=torch.int32).unsqueeze(0).expand(batch, -1).contiguous()
    cl = torch.full((batch,), npages * ps, dtype=torch.int32)
    got_l = tsk.qsa_mqa_decode_fp8(q, k_u8_p, k_sc_p, pt, cl, npages * ps)
    exp_l = fp8_logits[:, : npages * ps]
    assert torch.allclose(got_l, exp_l, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# Test 6: DS41F 4x1M & Qwen4 8x1M Sizing Math & VRAM Ledger Assertions
# ---------------------------------------------------------------------------


def test_ds41f_and_qwen4_vram_ledgers():
    # DS41F-1214: confirm reserve strictly drops below legacy 6.31 GiB so 46 hot expert slots hold!
    ds_reserve = tsk.compute_dsv4_tiered_kv_reserve_bytes(
        logical_tokens=4 * 1024 * 1024,
        gpu_hot_tokens=131072,
        swa_fixed_bytes=int(0.81 * (1024**3)),
        fixed_reserve_gb=0.0,
        enable_dspark=True,
        hot_mtp_gpu=True,
        draft_gpu_reserve_gb=3.45,
    )
    ds_reserve_gib = ds_reserve / (1024**3)
    print(f"\n[DS41F 4x1M tiered reserve] {ds_reserve_gib:.2f} GiB (legacy 847K reserve: 6.31 GiB)")
    assert ds_reserve_gib < 6.31, f"Expected reserve < 6.31 GiB, got {ds_reserve_gib:.2f}"
    # Check DS41F hot pool stays >= 46 slots/layer with free=29.21 GiB, mem_frac=0.83
    free_b = int(29.21 * (1024**3))
    total_b = int(40.0 * (1024**3))
    avail = free_b - int(total_b * (1.0 - 0.83))
    hot_budget = avail - ds_reserve
    # TP=2 intermediate size I=1152 (matches live DS41F ~8.96 MiB/expert)
    bytes_per_exp = 2 * 1152 * (5120 // 2) + 2 * 1152 * (5120 // 32) + 5120 * (1152 // 2) + 5120 * (1152 // 32)
    avg_slots = (hot_budget // bytes_per_exp) / 40.0
    print(f"[DS41F hot slots check] budget={hot_budget/(1024**3):.2f} GiB => {avg_slots:.1f} slots/layer")
    assert avg_slots >= 46.0, f"Hot slots dropped below 46: {avg_slots:.1f}"

    # Qwen4 8x1M (default approved baseline, group_size=32 FP16 scale -> 136 B/slot -> 2.92 GiB)
    q8 = tsk.compute_qwen4_tiered_vram_ledger(
        max_running_requests=8,
        logical_tokens=8 * 1024 * 1024,
        gpu_hot_tokens=655360,
        indexer_kv_dtype="fp8_e4m3",
    )
    print(f"[Qwen4 8x1M FP8 idx] used={q8['total_gpu_used_gb']:.2f} GiB headroom={q8['gpu_headroom_gb']:.2f} GiB host={q8['host_kv_gb']:.1f} GiB idx={q8['indexer_gb']:.2f} GiB")
    assert q8["gpu_headroom_gb"] >= 3.0
    assert abs(q8["host_kv_gb"] - 88.0) < 0.1
    assert q8["indexer_gb"] < 3.0

    # Qwen4 16x1M switchable check (also fits with FP8 idx + 240K hot KV!)
    q16 = tsk.compute_qwen4_tiered_vram_ledger(
        max_running_requests=16,
        logical_tokens=16 * 1024 * 1024,
        gpu_hot_tokens=245760,
        indexer_kv_dtype="fp8_e4m3",
    )
    print(f"[Qwen4 16x1M FP8 idx] used={q16['total_gpu_used_gb']:.2f} GiB headroom={q16['gpu_headroom_gb']:.2f} GiB host={q16['host_kv_gb']:.1f} GiB")
    assert q16["gpu_headroom_gb"] >= 2.3


# ---------------------------------------------------------------------------
# Test 7: Compiled C++ OpenMP Gather/Scatter Extension Smoke (if built)
# ---------------------------------------------------------------------------


def test_cpu_gather_ext_direct_if_available():
    ext = tsk.load_cpu_tiered_kv_ext(required=False)
    if ext is None:
        pytest.skip("cpu_tiered_kv_gather .so not compiled in this environment")
    buf = ext.alloc_numa_pinned_bytes(4096 * tsk.DSV4_HOST_STRIDE, -1, False, 4)
    host_u8 = buf.view(1, 4096, tsk.DSV4_HOST_STRIDE)
    src = torch.randint(0, 256, (100, tsk.DSV4_HOST_STRIDE), dtype=torch.uint8)
    ids = torch.randperm(4096)[:100].to(torch.int32).contiguous()
    ext.cpu_scatter_dsv4_tokens(host_u8, 0, ids, src, tsk.DSV4_PAYLOAD_BYTES, 4)
    out = torch.zeros((100, tsk.DSV4_HOST_STRIDE), dtype=torch.uint8)
    ext.cpu_gather_dsv4_tokens(host_u8, 0, ids, out, tsk.DSV4_PAYLOAD_BYTES, 4)
    assert torch.equal(out[:, : tsk.DSV4_PAYLOAD_BYTES], src[:, : tsk.DSV4_PAYLOAD_BYTES])


# ---------------------------------------------------------------------------
# Test 8: Regression — QSA FP8 MQA Decode Padded 8 Heads Multi-Batch (B=4/8)
# ---------------------------------------------------------------------------


def test_qsa_mqa_decode_fp8_padded_heads_multibatch():
    torch.manual_seed(1234)
    dim = 128
    real_heads = 4
    padded_heads = 8
    page_size = 64
    npages = 16
    total_k = npages * page_size
    max_model_len = total_k

    k_bf16 = torch.randn(total_k, 1, dim, dtype=torch.bfloat16)
    k_u8, k_sc = tsk.quantize_qsa_compressed_k_fp8_ref(k_bf16)
    k_deq = tsk.dequantize_qsa_compressed_k_fp8_ref(k_u8, k_sc, torch.float32)
    k_u8_p = k_u8.view(npages, page_size, 1, dim)
    k_sc_p = k_sc.view(npages, page_size, 1, tsk.QSA_INDEXER_NUM_GROUPS)

    for B in (4, 8):
        q_real = torch.randn(B, real_heads, dim, dtype=torch.bfloat16)
        # Ensure rows are strongly distinct so cross-row stride bleed or zero-pad reads fail loudly.
        q_real *= torch.linspace(0.5, 2.5, B, dtype=torch.bfloat16).view(B, 1, 1)
        q_padded = torch.zeros(B, padded_heads, dim, dtype=torch.bfloat16)
        q_padded[:, :real_heads, :] = q_real
        q_sliced = q_padded[:, :real_heads, :]  # non-contiguous stride=(1024, 128, 1)
        q_4d = q_real.unsqueeze(1)
        pt = torch.arange(npages, dtype=torch.int32).unsqueeze(0).expand(B, -1).contiguous()
        cl = torch.full((B,), total_k, dtype=torch.int32)

        inv_scale = 1.0 / math.sqrt(dim)
        ref = torch.relu(
            torch.einsum("bhd,nd->bnh", q_real.float(), k_deq.squeeze(1))
        ).sum(dim=-1) * inv_scale
        ref_top = torch.topk(ref, 32, dim=-1).indices

        for label, q_in in (
            ("padded_8h", q_padded),
            ("sliced_4h", q_sliced),
            ("contig_4h", q_real),
            ("4d_4h", q_4d),
        ):
            got = tsk.qsa_mqa_decode_fp8(q_in, k_u8_p, k_sc_p, pt, cl, max_model_len)
            max_err = (got - ref).abs().max().item()
            assert max_err < 1e-3, f"B={B} {label}: max_err={max_err}"
            got_top = torch.topk(got, 32, dim=-1).indices
            assert torch.equal(got_top, ref_top), f"B={B} {label}: topk mismatch!"
            # Explicitly confirm verify rows b=1,2,3 are non-zero and distinct from b=0.
            assert got[1].abs().sum().item() > 0.0
            assert not torch.allclose(got[1], got[0])


# ---------------------------------------------------------------------------
# Test 9: Regression — QSA Prefill Dedup Exact Causal Length & Adaptive Split
# ---------------------------------------------------------------------------


def test_qsa_prefill_dedup_exact_causal_and_adaptive_split():
    torch.manual_seed(5678)
    seq_len = 2500
    q_len = 64
    topk_w = 2051  # 2048 expanded + 3 tail tokens (positions 2048..2050)
    num_kv_heads = 2
    num_q_heads = 8
    head_dim = 256
    logical_tokens = 4096
    hot_tokens = 512
    scaling = 1.0 / math.sqrt(head_dim)

    mgr = tsk.TieredQSAKVManager(
        num_layers=1,
        logical_tokens=logical_tokens,
        gpu_hot_tokens=hot_tokens,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        elem_bytes=1,
        device="cpu",
        cpu_threads=4,
    )

    k_fp8 = (torch.randn(seq_len, num_kv_heads, head_dim) * 0.25).to(torch.float8_e4m3fn)
    v_fp8 = (torch.randn(seq_len, num_kv_heads, head_dim) * 0.25).to(torch.float8_e4m3fn)
    locs = torch.arange(1, seq_len + 1, dtype=torch.int32)
    mgr.write_kv(0, locs, k_fp8, v_fp8, is_prefill=True)

    req_to_token = torch.full((2, seq_len), -1, dtype=torch.int32)
    req_to_token[1, :seq_len] = locs

    # Construct high-overlap topk indices: all 64 queries share positions [0..2047]
    # and append recent tail tokens [seq_len-3, seq_len-2, seq_len-1] at slots 2048..2050.
    # Because unique_tokens (~2056) - q_len (64) = 1992 < 2051, the old bug _sub_sl=[_n_pk]
    # truncated slots 1992..2050 (dropping the tail tokens completely!).
    shared_base = torch.arange(0, 2048, dtype=torch.int32)
    tail = torch.tensor([seq_len - 3, seq_len - 2, seq_len - 1], dtype=torch.int32)
    topk_row = torch.cat([shared_base, tail], dim=0)
    topk_indices = topk_row.unsqueeze(0).expand(q_len, topk_w).contiguous()

    q = torch.randn(q_len, num_q_heads, head_dim, dtype=torch.float32)
    cu_seqlens_q = torch.tensor([0, q_len], dtype=torch.int32)

    # Faithfully mimic _sparse_gqa_chunk_prefill's visible / row_topk clamping formula.
    call_records = []

    def mock_triton_ck(q_sub, k_pk, v_pk, indices, cu_q, cu_k, kv_lens, scale):
        qs = int(cu_q[0].item())
        qe = int(cu_q[1].item())
        ks = int(cu_k[0].item())
        kv_len = int(kv_lens[0].item())
        nq = qe - qs
        call_records.append((nq, int(k_pk.shape[0]), kv_len))
        out = torch.zeros_like(q_sub)
        group_size = num_q_heads // num_kv_heads
        for qr in range(nq):
            visible = qr + kv_len - nq + 1
            row_topk = min(int(indices.shape[1]), visible)
            assert row_topk >= int(indices.shape[1]), (
                f"Tail truncation detected! qr={qr} kv_len={kv_len} nq={nq} visible={visible} topk={indices.shape[1]}"
            )
            idx_row = indices[qs + qr, :row_topk]
            valid = idx_row >= 0
            tok = idx_row[valid].long() + ks
            kk = k_pk[tok].float()
            vv = v_pk[tok].float()
            for g in range(num_kv_heads):
                qg = q_sub[qs + qr, g * group_size : (g + 1) * group_size].float()
                sc = torch.matmul(qg, kk[:, g].transpose(0, 1)) * scale
                p = torch.softmax(sc, dim=-1)
                out[qs + qr, g * group_size : (g + 1) * group_size] = torch.matmul(p, vv[:, g])
        return out

    # Brute-force full-context reference
    ref_out = torch.zeros_like(q)
    k_ref = k_fp8.float()
    v_ref = v_fp8.float()
    group_size = num_q_heads // num_kv_heads
    for qr in range(q_len):
        idx_row = topk_indices[qr].long()
        kk = k_ref[idx_row]
        vv = v_ref[idx_row]
        for g in range(num_kv_heads):
            qg = q[qr, g * group_size : (g + 1) * group_size]
            sc = torch.matmul(qg, kk[:, g].transpose(0, 1)) * scaling
            p = torch.softmax(sc, dim=-1)
            ref_out[qr, g * group_size : (g + 1) * group_size] = torch.matmul(p, vv[:, g])

    got_out = tsk.prefill_dedup_attention_qsa(
        mgr,
        0,
        q,
        req_to_token,
        [1],
        [seq_len],
        cu_seqlens_q,
        topk_indices,
        torch.float8_e4m3fn,
        scaling,
        mock_triton_ck,
        max_unique_tokens=16384,
        init_q_step=64,
    )
    max_diff = (got_out - ref_out).abs().max().item()
    print(f"\n[QSA prefill dedup exact causal] calls={call_records} max_diff={max_diff:.2e}")
    assert len(call_records) == 1
    assert max_diff < 1e-5

    # Also test adaptive binary splitting when max_unique_tokens is tighter than unique blocks.
    call_records.clear()
    # Use a disjoint topk so halving q_step reduces unique blocks below max_unique_tokens.
    disjoint_topk = torch.full((q_len, 8), -1, dtype=torch.int32)
    for r in range(q_len):
        base = r * 8
        disjoint_topk[r] = torch.arange(base, base + 8, dtype=torch.int32)
    ref_disjoint = torch.zeros_like(q)
    for qr in range(q_len):
        idx_row = disjoint_topk[qr].long()
        kk = k_ref[idx_row]
        vv = v_ref[idx_row]
        for g in range(num_kv_heads):
            qg = q[qr, g * group_size : (g + 1) * group_size]
            sc = torch.matmul(qg, kk[:, g].transpose(0, 1)) * scaling
            p = torch.softmax(sc, dim=-1)
            ref_disjoint[qr, g * group_size : (g + 1) * group_size] = torch.matmul(p, vv[:, g])

    got_disjoint = tsk.prefill_dedup_attention_qsa(
        mgr,
        0,
        q,
        req_to_token,
        [1],
        [seq_len],
        cu_seqlens_q,
        disjoint_topk,
        torch.float8_e4m3fn,
        scaling,
        mock_triton_ck,
        max_unique_tokens=128,
        init_q_step=64,
    )
    max_diff_split = (got_disjoint - ref_disjoint).abs().max().item()
    print(f"[QSA prefill dedup adaptive split] calls={call_records} max_diff={max_diff_split:.2e}")
    assert len(call_records) >= 4
    assert all(n_pk <= 128 for _, n_pk, _ in call_records)
    assert max_diff_split < 1e-5


# ---------------------------------------------------------------------------
# Test 10: Regression — QSA Block-0 Attention Sink Write & max_misses=65536
# ---------------------------------------------------------------------------


def test_qsa_write_kv_block0_and_max_misses():
    torch.manual_seed(9090)
    mgr_qsa = tsk.TieredQSAKVManager(
        num_layers=1,
        logical_tokens=256,
        gpu_hot_tokens=64,
        num_kv_heads=2,
        head_dim=256,
        elem_bytes=1,
        device="cpu",
    )
    mgr_ds = tsk.TieredDSV4KVManager(
        sources_by_ratio={2: [2], 1: [20]},
        full_logical_size=4096,
        gpu_hot_full_tokens=1024,
        page_size=256,
        device="cpu",
    )
    assert mgr_qsa.slot_tables[0].max_misses == 65536
    assert mgr_ds.get_ratio_pool(2)[0].slot_tables[0].max_misses == 65536
    assert tsk.get_qsa_prefill_max_unique_tokens() == 65536

    # Write logical tokens [1, 2, 3, 4, 5] including block 0 (tokens 1, 2, 3)
    locs = torch.tensor([1, 2, 3, 4, 5], dtype=torch.int32)
    k = (torch.randn(5, 2, 256) * 0.25).to(torch.float8_e4m3fn)
    v = (torch.randn(5, 2, 256) * 0.25).to(torch.float8_e4m3fn)
    hot_slots = mgr_qsa.write_kv(0, locs, k, v, is_prefill=True)

    # Verify host contains exact bytes for tokens 1..5
    for i, loc in enumerate([1, 2, 3, 4, 5]):
        blk = loc >> 2
        off = loc & 3
        assert torch.equal(mgr_qsa.host_k_u8[0][blk, off], k[i].view(torch.uint8))
        assert torch.equal(mgr_qsa.host_v_u8[0][blk, off], v[i].view(torch.uint8))

    # Verify block 0 was allocated a non-zero hot block and mirrored accurately into hot pool!
    assert int(mgr_qsa.slot_tables[0].logical_to_hot[0].item()) >= 1
    assert (hot_slots >= 4).all(), f"Expected real hot slots >= 4, got {hot_slots}"
    for i in range(5):
        hs = int(hot_slots[i].item())
        assert torch.equal(mgr_qsa.hot_k_u8[0][hs], k[i].view(torch.uint8))
        assert torch.equal(mgr_qsa.hot_v_u8[0][hs], v[i].view(torch.uint8))
