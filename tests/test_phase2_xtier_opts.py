"""CPU unit tests for Phase 2 XTier-inspired optimizations (W-TinyLFU + DSpark Context Recall)."""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import List

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_dummy_hot_pool(chm, E: int = 16, S: int = 4):
    H, I = 64, 32
    seed = list(range(S))
    e2s = torch.full((E,), -1, dtype=torch.int32)
    mask = torch.zeros((E,), dtype=torch.bool)
    for slot, eid in enumerate(seed):
        e2s[eid] = slot
        mask[eid] = True
    return chm._HotPoolLayer(
        expert_to_slot=e2s,
        is_hot_mask=mask,
        w13_u8=torch.zeros((S, 2 * I, H // 2), dtype=torch.uint8),
        s13_u8=torch.zeros((S, 2 * I, H // 32), dtype=torch.uint8),
        w2_u8=torch.zeros((S, H, I // 2), dtype=torch.uint8),
        s2_u8=torch.zeros((S, H, I // 32), dtype=torch.uint8),
        hot_eids_cpu=seed,
        freq_ema=torch.zeros((E,), dtype=torch.float32),
        doorkeeper=[False] * E,
        sketch=[0] * E,
        lifetime_counts=[0] * E,
    )


def test_wtinylfu_doorkeeper_and_aging(monkeypatch) -> None:
    chm = _load_mod("cuda_hybrid_moe", REPO_ROOT / "cuda" / "a100" / "cuda_hybrid_moe.py")
    monkeypatch.setenv("XTS_HOT_DYNAMIC", "1")
    monkeypatch.setenv("XTS_HOT_AGING_WINDOW", "100")

    hp = _make_dummy_hot_pool(chm, E=16, S=4)
    # Hot residents 0..3 build initial sketch weight.
    counts_hot = [0] * 16
    for e in range(4):
        counts_hot[e] = 5
    chm._wtinylfu_update_and_plan_swaps(hp, counts_hot, allow_refresh=True, is_prefill=False)
    assert all(hp.sketch[e] == 5 for e in range(4))

    # Cold 1-hit noise on expert 10 is caught by the 1-bit doorkeeper without polluting sketch.
    counts_noise = [0] * 16
    counts_noise[10] = 1
    swaps, _ = chm._wtinylfu_update_and_plan_swaps(hp, counts_noise, allow_refresh=True, is_prefill=False)
    assert swaps == []
    assert hp.doorkeeper[10] is True
    assert hp.sketch[10] == 0

    # Second hit on expert 10 admits it into the sketch.
    chm._wtinylfu_update_and_plan_swaps(hp, counts_noise, allow_refresh=True, is_prefill=False)
    assert hp.sketch[10] == 1

    # Crossing aging window halves sketch counts and resets doorkeeper.
    counts_age = [0] * 16
    counts_age[0] = 80  # cumulative ops = 20 + 1 + 1 + 80 = 102 >= 100
    chm._wtinylfu_update_and_plan_swaps(hp, counts_age, allow_refresh=False, is_prefill=False)
    assert hp.sketch[10] == 0  # 1 >> 1
    assert hp.doorkeeper[10] is False
    assert hp.sketch[0] == 7  # min(15, 5 + 80) >> 1 == 15 >> 1 == 7


def test_wtinylfu_burst_swap_on_hit_drop(monkeypatch) -> None:
    chm = _load_mod("cuda_hybrid_moe", REPO_ROOT / "cuda" / "a100" / "cuda_hybrid_moe.py")
    monkeypatch.setenv("XTS_HOT_DYNAMIC", "1")
    monkeypatch.setenv("XTS_HOT_BURST_DROP", "0.08")
    monkeypatch.setenv("XTS_HOT_BURST_FLOOR", "0.42")
    monkeypatch.setenv("XTS_HOT_BURST_COOLDOWN", "2")
    monkeypatch.setenv("XTS_HOT_BURST_MAX_SWAPS_PER_LAYER", "4")
    monkeypatch.setenv("XTS_HOT_MAX_SWAPS_PER_LAYER", "4")
    monkeypatch.setenv("XTS_HOT_AGING_WINDOW", "100000")

    hp = _make_dummy_hot_pool(chm, E=16, S=4)
    # Saturate residents 0..3 at hit_rate = 1.0 (samples_seen >= 128) and sketch = 15.
    warm = [0] * 16
    for e in range(4):
        warm[e] = 20
    for _ in range(3):
        swaps, burst = chm._wtinylfu_update_and_plan_swaps(hp, warm, allow_refresh=True)
        assert swaps == [] and not burst
    assert hp.samples_seen >= 128 and hp.hit_slow > 0.95

    # Sudden topic shift to experts 8..11: first triggers burst + sets cooldown; subsequent rounds complete recovery.
    shift = [0] * 16
    for e in range(8, 12):
        shift[e] = 12
    all_swaps = []
    burst_flags = []
    for _ in range(6):
        swaps, burst = chm._wtinylfu_update_and_plan_swaps(hp, shift, allow_refresh=True)
        burst_flags.append(burst)
        if swaps:
            all_swaps.extend(swaps)
            for slot, new_eid in swaps:
                hp.hot_eids_cpu[slot] = new_eid
    assert burst_flags[0] is True
    assert burst_flags[1] is False and burst_flags[2] is False  # cooldown=2 suppresses consecutive bursts
    assert set(e for _, e in all_swaps) >= {8, 9, 10, 11}, all_swaps


def test_wtinylfu_prefill_prewarm(monkeypatch) -> None:
    chm = _load_mod("cuda_hybrid_moe", REPO_ROOT / "cuda" / "a100" / "cuda_hybrid_moe.py")
    monkeypatch.setenv("XTS_HOT_DYNAMIC", "1")
    monkeypatch.setenv("XTS_HOT_PREWARM", "1")
    monkeypatch.setenv("XTS_HOT_PREWARM_MAX_SWAPS_PER_LAYER", "4")

    hp = _make_dummy_hot_pool(chm, E=16, S=4)
    for e in range(4):
        hp.sketch[e] = 6

    prefill_counts = [0] * 16
    prefill_counts[12] = 20
    prefill_counts[14] = 16
    swaps, _ = chm._wtinylfu_update_and_plan_swaps(
        hp, prefill_counts, allow_refresh=True, is_prefill=True
    )
    swapped_eids = {new_eid for _, new_eid in swaps}
    assert {12, 14}.issubset(swapped_eids), swaps


def test_decode_step_counts_scatter_ignores_masked_rows(monkeypatch) -> None:
    chm = _load_mod("cuda_hybrid_moe", REPO_ROOT / "cuda" / "a100" / "cuda_hybrid_moe.py")

    E, H, I, S = 8, 64, 32, 2
    hp = _make_dummy_hot_pool(chm, E=E, S=S)
    hp.pool_idx = 0

    class _FakeEng:
        def prepare_decode_buffers(self, T, K):
            pass

        def cpu_decode(self, stream_ptr, T, K, h_ptr, ids_ptr, wts_ptr, out_ptr, lid, flags):
            return 0

        def copy_hostbuf_to_device_2d(self, *args):
            # Return expected byte transfer length depending on kind=args[0].
            kind = int(args[0])
            cbytes = int(args[6])
            Et = int(args[7])
            return cbytes * Et

    layer = types.SimpleNamespace(
        num_local_experts=E,
        hidden_size=H,
        intermediate_size_per_partition=I,
        top_k=2,
        layer_id=0,
        _xts_cpu_moe_engine=_FakeEng(),
        _xts_shard_geo={"ns": 1, "w13_cbytes": 16, "w13_crows": 32, "w2_cbytes": 16, "w2_crows": 32},
        _xts_max_decode_tokens=16,
        _xts_hot_pool=None,  # Keep use_hot False so sm80 CUDA ops aren't imported on CPU test.
    )

    dummy_stream = types.SimpleNamespace(cuda_stream=0)
    st = chm._DeviceRingState(
        device=torch.device("cpu"),
        hidden_size=H,
        inter_size=I,
        tile_e=4,
        nslots=2,
        ns=1,
        per13=32,
        per2=16,
        layout="rowmajor",
        max_decode_tokens=16,
        side_stream=dummy_stream,
        d2h_stream=dummy_stream,
        cpu_h2d_stream=dummy_stream,
        hot_decode_stream=dummy_stream,
        ring=[],
        dma_w13_nodes=[],
        dma_w2_nodes=[],
        dma_s13=None,
        dma_s2=None,
        decode_out_f32=torch.zeros((16, H), dtype=torch.float32),
        hot_decode_out_f32=torch.zeros((16, H), dtype=torch.float32),
        hot_layers=[layer],
        hot_step_counts=torch.zeros((1, E + 1), dtype=torch.int32),
        hot_ones_i32=torch.ones((128,), dtype=torch.int32),
        hot_counts_pin=torch.zeros((1, E), dtype=torch.int32),
        hot_counts_ev=object(),
        hot_counts_pending=False,
    )
    old_states = dict(chm._DEVICE_STATES)
    try:
        chm._DEVICE_STATES[0] = st
        layer._xts_hot_pool = hp

        # Before hot_warmup_done is True, dummy capture counts are discarded cleanly.
        monkeypatch.setenv("XTS_HOT_DYNAMIC", "1")
        monkeypatch.setenv("XTS_HOT_DECODE_POLL_STEPS", "1")
        st.hot_warmup_done = False
        st.hot_step_counts.fill_(99)
        chm.maybe_poll_decode_hot_pools(torch.device("cpu"), tp_rank=0)
        assert st.hot_warmup_done is True
        assert int(st.hot_step_counts.sum().item()) == 0
        assert hp.samples_seen == 0

        # Test direct accumulation matching _cpu_decode_forward logic with active flags masked.
        chm.mask_active_token_flags(torch.tensor(2, dtype=torch.int64), 4)
        flags = chm.get_active_token_flags(torch.device("cpu"))
        topk_ids = torch.tensor([[3, 4], [5, 3], [7, 7], [6, 6]], dtype=torch.int32)
        T = int(topk_ids.shape[0])
        valid_ids = (topk_ids >= 0) & (topk_ids < E) & flags[:T].unsqueeze(1)
        safe_ids = torch.where(valid_ids, topk_ids, 0).to(torch.int32)
        flat_idx = torch.where(valid_ids.reshape(-1), safe_ids.reshape(-1), E).long()
        st.hot_step_counts[0].scatter_add_(0, flat_idx, st.hot_ones_i32[: flat_idx.numel()])

        # Rows 2 and 3 were masked out -> their experts (6, 7) went to sink E and must stay 0 in [:E].
        assert st.hot_step_counts[0, :E].tolist() == [0, 0, 0, 2, 1, 1, 0, 0]
        assert int(st.hot_step_counts[0, E].item()) == 4

        # Poll steps=1: round 1 queues snapshot; round 2 processes it cleanly.
        chm.maybe_poll_decode_hot_pools(torch.device("cpu"), tp_rank=0)
        assert st.hot_counts_pending is True
        assert int(st.hot_step_counts.sum().item()) == 0

        # Next step triggers Phase A consumption without blocking + exercises _apply_hot_pool_swaps.
        chm.maybe_poll_decode_hot_pools(torch.device("cpu"), tp_rank=0)
        assert hp.samples_seen == 4
        assert hp.lifetime_counts[:E] == [0, 0, 0, 2, 1, 1, 0, 0]
        swapped = chm._apply_hot_pool_swaps(layer, hp, st, [(0, 5)])
        assert swapped == 1 and hp.hot_eids_cpu[0] == 5
        assert int(hp.expert_to_slot[5].item()) == 0 and bool(hp.is_hot_mask[5].item()) is True
        assert int(hp.expert_to_slot[0].item()) == -1 and bool(hp.is_hot_mask[0].item()) is False
    finally:
        chm.reset_active_token_flags(chm.get_active_token_flags(torch.device("cpu")), 4)
        chm._DEVICE_STATES.clear()
        chm._DEVICE_STATES.update(old_states)


def test_dspark_recall_4gram_3gram_and_overlap_ctx(monkeypatch) -> None:
    dr = _load_mod("dspark_recall", REPO_ROOT / "cuda" / "a100" / "dspark_recall.py")
    monkeypatch.setenv("XTS_DSPARK_RECALL", "1")
    monkeypatch.setenv("XTS_DSPARK_RECALL_INGEST_STEP", "16")

    recall = dr.DsparkContextRecall(gamma=4, device="cpu", max_slots=4, table_cap=512, tp_rank=0)
    assert recall.table_keys.shape[1] == recall.table_cap + 1
    assert int(recall._sentinel_t.item()) == recall.table_cap
    prompt_exact = [10, 11, 12, 13, 14, 15, 16, 17, 99, 10, 11, 12]
    req0 = types.SimpleNamespace(rid="req-a", origin_input_ids=prompt_exact, output_ids=[])
    req_miss = types.SimpleNamespace(rid="req-b", origin_input_ids=[50, 51, 52, 53], output_ids=[])
    batch = types.SimpleNamespace(reqs=[req0, req_miss])

    draft_block_ids = torch.tensor([[13, 0, 0, 0], [54, 0, 0, 0]], dtype=torch.int64)
    draft_tokens = torch.tensor([[900, 901, 902, 903], [800, 801, 802, 803]], dtype=torch.int64)
    confidence = torch.tensor([[0.4, 0.3, 0.2, 0.1], [0.9, 0.8, 0.7, 0.6]], dtype=torch.float32)
    epi = types.SimpleNamespace(draft_tokens_buf=torch.zeros((8,), dtype=torch.int64))

    new_conf = recall.apply_proposal_override(
        batch=batch,
        draft_block_ids=draft_block_ids,
        draft_tokens=draft_tokens,
        confidence=confidence,
        verify_epilogue=epi,
    )
    assert draft_tokens[0].tolist() == [14, 15, 16, 17]
    assert draft_tokens[1].tolist() == [800, 801, 802, 803]
    assert epi.draft_tokens_buf[:4].tolist() == [14, 15, 16, 17]
    assert new_conf[0].tolist() == [1.0, 1.0, 1.0, 1.0]
    assert torch.allclose(new_conf[1], confidence[1])

    # Advance verify window (anchor + 2 accepted drafts => commit_len=3).
    verify_ids_2d = torch.cat([draft_block_ids[:, :1], draft_tokens], dim=1)
    recall.update_after_verify(verify_ids_2d=verify_ids_2d, commit_lens=torch.tensor([3, 1], dtype=torch.int64))
    assert recall.recent_ctx[recall._lru["req-a"].slot, :7].tolist()[-3:] == [13, 14, 15]

    # Small output growth (<16 tokens) is throttled; >=16 tokens triggers branchless zero-sync ingest.
    req0.output_ids = [13, 14, 70, 71, 72, 73, 74, 75, 76, 70]  # +10 < 16 -> throttled
    recall._ensure_and_ingest(batch.reqs)
    assert recall._lru["req-a"].indexed_len == len(prompt_exact)
    req0.output_ids.extend([80, 81, 82, 83, 84, 85, 86])  # +17 >= 16 -> ingests
    recall._ensure_and_ingest(batch.reqs)
    assert recall._lru["req-a"].indexed_len == len(prompt_exact) + len(req0.output_ids)
    dt_inc = torch.tensor([[0, 0, 0, 0], [0, 0, 0, 0]], dtype=torch.int64)
    recall.recent_ctx[recall._lru["req-a"].slot, :7] = torch.tensor([0, 0, 0, 0, 70, 71, 72], dtype=torch.int64)
    recall.apply_proposal_override(
        batch=batch,
        draft_block_ids=torch.tensor([[73, 0, 0, 0], [999, 0, 0, 0]], dtype=torch.int64),
        draft_tokens=dt_inc,
    )
    assert dt_inc[0].tolist() == [74, 75, 76, 70]

    # Two distinct keys colliding on bucket b0 both survive via sentinel-safe b1 spill.
    k_a = (7 << 9) | 5  # bucket 5
    k_b = (9 << 9) | 5  # collides on bucket 5
    recall._scatter_insert_ngrams(
        slot=recall._lru["req-a"].slot,
        keys=torch.tensor([k_a, k_b], dtype=torch.int64),
        vals=torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.int32),
        lens=torch.tensor([4, 4], dtype=torch.uint8),
        pos=torch.tensor([9000, 9001], dtype=torch.int64),
    )
    slots_q = torch.tensor([recall._lru["req-a"].slot, recall._lru["req-a"].slot], dtype=torch.int64)
    matched, hlen, hvals = recall._lookup_ngram(
        slots_q, torch.tensor([k_a, k_b], dtype=torch.int64), torch.tensor([True, True])
    )
    assert matched.tolist() == [True, True] and hlen.tolist() == [4, 4]
    assert hvals.tolist() == [[1, 2, 3, 4], [5, 6, 7, 8]]

    # 3-gram partial match (len=1) zeroes trailing confidence so compact verifier truncates neural tail.
    req_short = types.SimpleNamespace(rid="req-s", origin_input_ids=[810, 811, 812, 813, 814], output_ids=[])
    b_s = types.SimpleNamespace(reqs=[req_short])
    recall._ensure_and_ingest(b_s.reqs)
    slot_s = recall._lru["req-s"].slot
    recall.recent_ctx[slot_s, :7] = torch.tensor([-1, -1, -1, -1, 99, 811, 812], dtype=torch.int64)
    dt_p = torch.tensor([[900, 901, 902, 903]], dtype=torch.int64)
    cf_p = torch.tensor([[0.5, 0.5, 0.5, 0.5]], dtype=torch.float32)
    out_cf_s = recall.apply_proposal_override(
        batch=b_s,
        draft_block_ids=torch.tensor([[813, 0, 0, 0]], dtype=torch.int64),
        draft_tokens=dt_p,
        confidence=cf_p,
    )
    assert dt_p[0].tolist() == [814, 901, 902, 903]
    assert out_cf_s[0].tolist() == [1.0, 0.0, 0.0, 0.0]


def test_dspark_recall_lossless_sampling_logits(monkeypatch) -> None:
    dr = _load_mod("dspark_recall", REPO_ROOT / "cuda" / "a100" / "dspark_recall.py")
    monkeypatch.setenv("XTS_DSPARK_RECALL", "1")

    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        recall = dr.DsparkContextRecall(gamma=4, device="cpu", max_slots=4, table_cap=256, tp_rank=0)
        req_hit = types.SimpleNamespace(
            rid="hit", origin_input_ids=[10, 11, 12, 13, 14, 15, 16, 17, 99, 10, 11, 12], output_ids=[]
        )
        req_miss = types.SimpleNamespace(rid="miss", origin_input_ids=[1, 2, 3, 4], output_ids=[])
        batch = types.SimpleNamespace(reqs=[req_hit, req_miss])

        vocab = 32
        torch.manual_seed(0)
        logits = torch.randn((2, 4, vocab), dtype=dtype)
        miss_orig = logits[1].clone()
        draft_block_ids = torch.tensor([[13, 0, 0, 0], [50, 0, 0, 0]], dtype=torch.int64)
        draft_tokens = torch.tensor([[0, 0, 0, 0], [5, 6, 7, 8]], dtype=torch.int64)

        recall.apply_proposal_override(
            batch=batch,
            draft_block_ids=draft_block_ids,
            draft_tokens=draft_tokens,
            corrected_logits=logits,
        )
        # Miss row must remain bit-for-bit identical.
        assert torch.equal(logits[1], miss_orig)

        # Hit row must yield exact one-hot softmax across all non-zero temperatures with zero NaNs.
        for temp in (0.1, 0.6, 1.5):
            probs = torch.softmax((logits[0].float() / temp), dim=-1)
            assert not torch.isnan(probs).any()
            for pos, expected_tok in enumerate([14, 15, 16, 17]):
                expected = torch.zeros(vocab, dtype=torch.float32)
                expected[expected_tok] = 1.0
                assert torch.allclose(probs[pos], expected, atol=1e-6)


def test_dspark_recall_bypass_and_disable(monkeypatch) -> None:
    dr = _load_mod("dspark_recall", REPO_ROOT / "cuda" / "a100" / "dspark_recall.py")
    recall = dr.DsparkContextRecall(gamma=4, device="cpu", max_slots=4, table_cap=256, tp_rank=0)

    req = types.SimpleNamespace(
        rid="req-bp", origin_input_ids=[10, 11, 12, 13, 14, 15, 16, 17, 99, 10, 11, 12], output_ids=[]
    )
    batch = types.SimpleNamespace(reqs=[req])
    db = torch.tensor([[13, 0, 0, 0]], dtype=torch.int64)
    dt = torch.tensor([[900, 901, 902, 903]], dtype=torch.int64)
    cf = torch.tensor([[0.2, 0.2, 0.2, 0.2]], dtype=torch.float32)

    # bypass_draft=True preserves draft_tokens & confidence while still tracking anchor in recent_ctx.
    monkeypatch.setenv("XTS_DSPARK_RECALL", "1")
    out_cf = recall.apply_proposal_override(
        batch=batch, draft_block_ids=db, draft_tokens=dt, confidence=cf, bypass_draft=True
    )
    assert dt[0].tolist() == [900, 901, 902, 903]
    assert out_cf is cf
    assert int(recall.recent_ctx[recall._lru["req-bp"].slot, 7].item()) == 13

    # XTS_DSPARK_RECALL=0 disables completely.
    monkeypatch.setenv("XTS_DSPARK_RECALL", "0")
    out_cf2 = recall.apply_proposal_override(
        batch=batch, draft_block_ids=db, draft_tokens=dt, confidence=cf, bypass_draft=False
    )
    assert dt[0].tolist() == [900, 901, 902, 903]
    assert out_cf2 is cf
