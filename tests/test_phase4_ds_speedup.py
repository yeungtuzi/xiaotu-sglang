"""CPU unit tests for Phase 4 XTier v0.2.2-v0.2.5 strictly lossless DS4.1 speedups."""
from __future__ import annotations

import dataclasses
import importlib.util
import py_compile
import sys
import types
from pathlib import Path
from typing import List

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _fake_tp_sync_env(monkeypatch, captured: list):
    class _FakeTpSync:
        def sync(self, site, tensor):
            captured.append((site, tensor.clone()))

    fake_tp_mod = types.SimpleNamespace(
        SpecTpSyncSite=types.SimpleNamespace(DSPARK_PLAN="DSPARK_PLAN")
    )
    monkeypatch.setitem(sys.modules, "sglang", types.ModuleType("sglang"))
    monkeypatch.setitem(sys.modules, "sglang.srt", types.ModuleType("sglang.srt"))
    monkeypatch.setitem(
        sys.modules, "sglang.srt.speculative", types.ModuleType("sglang.srt.speculative")
    )
    monkeypatch.setitem(sys.modules, "sglang.srt.speculative.spec_tp_sync", fake_tp_mod)
    return _FakeTpSync()


def test_recall_multimodal_sentinel_sanitization(monkeypatch) -> None:
    dr = _load_mod("dspark_recall", REPO_ROOT / "cuda" / "a100" / "dspark_recall.py")
    monkeypatch.setenv("XTS_DSPARK_RECALL", "1")
    vocab = 129_280
    rec = dr.DsparkContextRecall(
        gamma=5, device="cpu", max_slots=8, table_cap=1024, min_ngram=3, max_token_id=vocab
    )
    # 62-bit positive-low32 and negative-low32 multimodal pad values (as SGLang creates)
    mm_pos = 1_000_000 + (1 << 33) + 42
    mm_neg = 1_000_000 + (1 << 34) + 0xFFFF_FFF0
    origin = [10, 11, 12, 13, 14, 15, mm_pos, 16, 17, 18, mm_neg, 19, 20, 21, 22]
    # Add tail ending right before a sentinel -> must NOT propose sentinel!
    req1 = types.SimpleNamespace(
        rid="mm-1",
        origin_input_ids=origin + [10, 11, 12],
        output_ids=[13],
    )
    batch1 = types.SimpleNamespace(reqs=[req1], has_grammar=False)
    draft_ids = torch.tensor([[13, 0, 0, 0, 0]], dtype=torch.int64)
    drafts = torch.full((1, 5), 99, dtype=torch.int64)
    conf = torch.full((1, 5), 0.5, dtype=torch.float32)

    out_conf = rec.apply_proposal_override(
        batch=batch1,
        draft_block_ids=draft_ids,
        draft_tokens=drafts,
        confidence=conf,
    )
    # 10,11,12,13 -> continuation is [14, 15] then STOPS at mm_pos sentinel!
    assert drafts[0, 0].item() == 14
    assert drafts[0, 1].item() == 15
    assert drafts[0, 2].item() == 99
    assert drafts[0, 3].item() == 99
    assert drafts[0, 4].item() == 99
    assert bool(((drafts >= 0) & (drafts < vocab)).all())
    assert out_conf[0, 0].item() == 1.0 and out_conf[0, 1].item() == 1.0
    assert out_conf[0, 2].item() == 0.0

    # Anchor itself being a sentinel must never match or crash.
    req2 = types.SimpleNamespace(
        rid="mm-2",
        origin_input_ids=origin + [mm_neg, 19, 20, 21],
        output_ids=[],
    )
    batch2 = types.SimpleNamespace(reqs=[req2], has_grammar=False)
    drafts2 = torch.full((1, 5), 77, dtype=torch.int64)
    rec.apply_proposal_override(
        batch=batch2,
        draft_block_ids=torch.tensor([[mm_pos, 0, 0, 0, 0]], dtype=torch.int64),
        draft_tokens=drafts2,
    )
    assert torch.equal(drafts2, torch.full((1, 5), 77, dtype=torch.int64))


def test_recall_has_grammar_bypass(monkeypatch) -> None:
    dr = _load_mod("dspark_recall", REPO_ROOT / "cuda" / "a100" / "dspark_recall.py")
    monkeypatch.setenv("XTS_DSPARK_RECALL", "1")
    rec = dr.DsparkContextRecall(gamma=4, device="cpu", max_slots=4, table_cap=256)
    req = types.SimpleNamespace(rid="g-1", origin_input_ids=[1, 2, 3, 4, 5, 6, 7, 1, 2, 3], output_ids=[4])
    batch = types.SimpleNamespace(reqs=[req], has_grammar=True)
    drafts = torch.full((1, 4), 88, dtype=torch.int64)
    conf = torch.full((1, 4), 0.3, dtype=torch.float32)
    out_conf = rec.apply_proposal_override(
        batch=batch,
        draft_block_ids=torch.tensor([[4, 0, 0, 0]], dtype=torch.int64),
        draft_tokens=drafts,
        confidence=conf,
    )
    assert torch.equal(drafts, torch.full((1, 4), 88, dtype=torch.int64))
    assert torch.equal(out_conf, conf)
    assert rec.last_override_mask is None


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("temp", [0.2, 0.6, 1.0])
@pytest.mark.parametrize("alpha", [0.3, 0.75])
def test_stochastic_sam_mix_strict_tvd_zero(dtype, temp, alpha) -> None:
    dr = _load_mod("dspark_recall", REPO_ROOT / "cuda" / "a100" / "dspark_recall.py")
    torch.manual_seed(1234)
    bs, g, V = 2, 3, 64
    base_logits = torch.randn((bs, g, V), dtype=torch.float32).to(dtype)
    q_old = torch.softmax(base_logits.float() / temp, dim=-1)

    logits = base_logits.clone()
    overwrite = torch.tensor([[True, False, True], [True, True, False]], dtype=torch.bool)
    sam_tokens = torch.tensor([[5, 1, 17], [9, 31, 2]], dtype=torch.int64)
    neural_tokens = torch.tensor([[0, 2, 3], [4, 5, 6]], dtype=torch.int64)
    out_tokens = neural_tokens.clone()
    temps = torch.tensor([temp, temp], dtype=torch.float32)
    greedy_mask = torch.tensor([False, False], dtype=torch.bool)
    coins = torch.tensor([[0.05, 0.5, 0.99], [0.99, 0.01, 0.5]], dtype=torch.float32)

    alpha_eff = dr.stochastic_sam_mix(
        logits,
        overwrite,
        sam_tokens,
        neural_tokens,
        out_tokens,
        temps,
        greedy_mask,
        alpha=alpha,
        coins=coins,
    )
    assert alpha_eff is not None
    q_new = torch.softmax(logits.float() / temp, dim=-1)

    for b in range(bs):
        for j in range(g):
            if not overwrite[b, j]:
                assert torch.equal(logits[b, j], base_logits[b, j])
                assert out_tokens[b, j].item() == neural_tokens[b, j].item()
                continue
            a = float(alpha_eff[b, j].item())
            t_sam = int(sam_tokens[b, j].item())
            expected = (1.0 - a) * q_old[b, j]
            expected[t_sam] += a
            tvd = 0.5 * (q_new[b, j] - expected).abs().sum().item()
            assert tvd < 1e-5, f"TVD={tvd} exceeded 1e-5 for dtype={dtype} T={temp} alpha={alpha}"
            # Non-sam entries must stay finite (never collapsed to -inf!)
            other_mask = torch.ones(V, dtype=torch.bool)
            other_mask[t_sam] = False
            assert torch.isfinite(logits[b, j, other_mask]).all()
            exp_tok = t_sam if float(coins[b, j].item()) < a else int(neural_tokens[b, j].item())
            assert out_tokens[b, j].item() == exp_tok


def test_stochastic_sam_mix_edge_cases() -> None:
    dr = _load_mod("dspark_recall", REPO_ROOT / "cuda" / "a100" / "dspark_recall.py")
    V = 16
    base = torch.randn((1, 2, V), dtype=torch.float32)
    ow = torch.tensor([[True, True]], dtype=torch.bool)
    sam = torch.tensor([[3, 7]], dtype=torch.int64)
    neu = torch.tensor([[1, 2]], dtype=torch.int64)

    # Greedy row preserves sam_tok without mutating logits.
    l_g = base.clone()
    out_g = neu.clone()
    dr.stochastic_sam_mix(
        l_g, ow, sam, neu, out_g,
        torch.tensor([0.8]), torch.tensor([True]), alpha=0.5,
    )
    assert torch.equal(out_g, sam)
    assert torch.equal(l_g, base)

    # alpha=1.0 produces exact one-hot.
    l_1 = base.clone()
    out_1 = neu.clone()
    dr.stochastic_sam_mix(
        l_1, ow, sam, neu, out_1,
        torch.tensor([0.8]), torch.tensor([False]), alpha=1.0,
    )
    assert torch.equal(out_1, sam)
    assert l_1[0, 0, 3].item() == 0.0 and torch.isneginf(l_1[0, 0, 0])

    # alpha=0.0 keeps neural tokens & logits untouched.
    l_0 = base.clone()
    out_0 = neu.clone()
    dr.stochastic_sam_mix(
        l_0, ow, sam, neu, out_0,
        torch.tensor([0.8]), torch.tensor([False]), alpha=0.0,
    )
    assert torch.equal(out_0, neu)
    assert torch.equal(l_0, base)


def test_recall_superblock_mixed_prefix_and_onehot_extension(monkeypatch) -> None:
    dr = _load_mod("dspark_recall", REPO_ROOT / "cuda" / "a100" / "dspark_recall.py")
    monkeypatch.setenv("XTS_DSPARK_RECALL", "1")
    monkeypatch.setenv("XTS_DSPARK_RECALL_STOCHASTIC_ALPHA", "0.75")
    gamma, ng, V = 11, 5, 32
    rec = dr.DsparkContextRecall(gamma=gamma, device="cpu", max_slots=4, table_cap=256, max_token_id=V)
    # Prompt has 4-gram [1,2,3,4] followed by 9 tokens [5..13] plus [1,2,3] -> wait:
    # make origin end at [1,2,3] with a distinct token 29 before [1,2,3] so continuation is [5..14, 29]!
    # Use 8 continuation tokens [5..12] plus [29] separated by a sentinel 999 (>= V) so slot 10 misses cleanly.
    seq = [1, 2, 3, 4] + list(range(5, 15)) + [999, 1, 2, 3]
    req = types.SimpleNamespace(rid="sb-1", origin_input_ids=seq, output_ids=[4])
    batch = types.SimpleNamespace(reqs=[req], has_grammar=False)
    draft_tokens = torch.full((1, gamma), 20, dtype=torch.int64)
    corrected = torch.randn((1, gamma, V), dtype=torch.bfloat16)
    corrected[:, ng:, :] = float("-inf")
    corrected[:, ng:, 0] = 0.0
    conf = torch.full((1, gamma), 0.4, dtype=torch.float32)
    epi = types.SimpleNamespace(draft_tokens_buf=torch.zeros((gamma,), dtype=torch.int64))
    coins = torch.zeros((1, ng), dtype=torch.float32)  # force SAM pick on prefix

    out_conf = rec.apply_proposal_override(
        batch=batch,
        draft_block_ids=torch.tensor([[4] + [0] * (gamma - 1)], dtype=torch.int64),
        draft_tokens=draft_tokens,
        confidence=conf,
        corrected_logits=corrected,
        verify_epilogue=epi,
        neural_gamma=ng,
        greedy_mask=torch.tensor([False]),
        temperatures=torch.tensor([0.6]),
        coins=coins,
    )
    # Prefix [0:5] stays finite on non-recalled tokens (stochastic_sam_mix)!
    assert torch.isfinite(corrected[0, 0]).all()
    assert draft_tokens[0, 0].item() == 5 and draft_tokens[0, 4].item() == 9
    # Extension [5:10] recalled tokens [10..14] use exact one-hot; slot 10 hits sentinel 999 so stops cleanly.
    for j, expected_tok in enumerate([10, 11, 12, 13, 14], start=5):
        assert draft_tokens[0, j].item() == expected_tok
        assert corrected[0, j, expected_tok].item() == 0.0
        assert torch.isneginf(corrected[0, j, 0])
        assert out_conf[0, j].item() == 1.0
    assert draft_tokens[0, 10].item() == 20
    assert out_conf[0, 10].item() == 0.0
    assert torch.equal(epi.draft_tokens_buf, draft_tokens[0])
    assert rec.last_override_mask is not None and int(rec.last_override_mask[0].sum().item()) == 10


def test_dinkelbach_renewal_exact_match_and_sps_table() -> None:
    da = _load_mod("dspark_adaptive", REPO_ROOT / "cuda" / "a100" / "dspark_adaptive.py")
    da.reset_dinkelbach_cache()

    class _MockSps:
        def step_time(self, *, num_reqs: int, budget: int) -> float:
            assert num_reqs == 1
            return {1: 0.030, 2: 0.045, 3: 0.045, 4: 0.045, 5: 0.050}.get(budget, 0.075)

    cv_sps = da.build_renewal_cost_vector(11, sps_table=_MockSps())
    assert cv_sps.shape == (11,)
    assert torch.all(cv_sps[1:] >= cv_sps[:-1])

    cv = da.build_renewal_cost_vector(11)
    assert cv.shape == (11,)
    conf = torch.tensor(
        [
            [0.98, 0.96, 0.95, 0.92, 0.90, 0.10, 0.05, 0.05, 0.05, 0.05, 0.05],
            [0.20, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10],
            [0.99] * 11,
        ],
        dtype=torch.float32,
    )
    got = da.dinkelbach_keep(conf, cv)
    for r in range(conf.shape[0]):
        best_k, best_rate = 1, -1.0
        surv = 1.0
        acc = 1.0
        for k in range(1, 12):
            surv *= float(conf[r, k - 1].item())
            acc += surv
            rate = acc / float(cv[k - 1].item())
            if rate > best_rate:
                best_rate = rate
                best_k = k
        assert int(got[r].item()) == best_k


def test_maybe_truncate_dinkelbach_and_superblock_tiers(monkeypatch) -> None:
    da = _load_mod("dspark_adaptive", REPO_ROOT / "cuda" / "a100" / "dspark_adaptive.py")
    da.reset_truncate_log_state()
    da.reset_dinkelbach_cache()

    class _FakeLayout:
        def __init__(self, verify_lens: torch.Tensor, graph_num_tokens: int) -> None:
            self.verify_lens = verify_lens
            self.graph_num_tokens = graph_num_tokens

        @classmethod
        def from_verify_lens_device(cls, *, verify_lens: torch.Tensor, graph_num_tokens: int):
            return cls(verify_lens=verify_lens, graph_num_tokens=graph_num_tokens)

    synced: list = []
    tp_sync = _fake_tp_sync_env(monkeypatch, synced)
    monkeypatch.setenv("XTS_DSPARK_DINKELBACH", "1")
    monkeypatch.setenv("XTS_DSPARK_TRUNCATE", "0")

    # bs=1 prose step with tier_hint=6 caps graph tier to 6 and verify_len <= 6.
    lay1 = _FakeLayout(torch.tensor([12], dtype=torch.int32), graph_num_tokens=12)
    c1 = torch.full((1, 11), 0.99, dtype=torch.float32)
    out1 = da.maybe_truncate_compact_layout(
        lay1, c1, verify_num_draft_tokens=12, tp_sync=tp_sync,
        tier_hint=6, max_req_keep=5, capture_tiers=[6, 12, 18, 24],
    )
    assert out1.graph_num_tokens == 6
    assert out1.verify_lens.tolist() == [6]

    # bs=1 superblock step with tier_hint=12 opens full 12-token tier.
    out2 = da.maybe_truncate_compact_layout(
        lay1, c1, verify_num_draft_tokens=12, tp_sync=tp_sync,
        tier_hint=12, max_req_keep=11, capture_tiers=[6, 12, 18, 24],
    )
    assert out2.graph_num_tokens == 12
    assert out2.verify_lens.tolist() == [12]

    # bs=2 clamped to max_req_keep=5 tightens tier to 12.
    lay2 = _FakeLayout(torch.tensor([12, 12], dtype=torch.int32), graph_num_tokens=24)
    c2 = torch.full((2, 11), 0.99, dtype=torch.float32)
    out3 = da.maybe_truncate_compact_layout(
        lay2, c2, verify_num_draft_tokens=12, tp_sync=tp_sync,
        tier_hint=12, max_req_keep=5, capture_tiers=[6, 12, 18, 24],
    )
    assert out3.graph_num_tokens == 12
    assert out3.verify_lens.tolist() == [6, 6]
    assert len(synced) == 3


def test_superblock_resolve_and_widen_and_buckets(monkeypatch) -> None:
    sb = _load_mod("dspark_superblock", REPO_ROOT / "cuda" / "a100" / "dspark_superblock.py")
    sb.reset_superblock_state()

    @dataclasses.dataclass(frozen=True)
    class _DraftBlock:
        draft_tokens: torch.Tensor
        corrected_logits: torch.Tensor
        greedy_mask: torch.Tensor
        temperatures: torch.Tensor

    @dataclasses.dataclass(frozen=True)
    class _Proposal:
        draft_block_ids: torch.Tensor
        draft_block: _DraftBlock
        draft_hidden: object
        confidence: torch.Tensor
        confidence_tap: object = None
        folded: bool = False

    cfg = types.SimpleNamespace(dspark_block_size=5)
    monkeypatch.setenv("XTS_DSPARK_SUPERBLOCK", "1")
    monkeypatch.delenv("XTS_DSPARK_DRAFT_GAMMA", raising=False)
    # Default block_size=5 -> no-op
    assert sb.resolve_draft_gamma(cfg, 5) is None
    # verify_gamma=11 -> decoupled draft_gamma=5
    assert sb.resolve_draft_gamma(cfg, 11) == 5
    # Env override & disable
    monkeypatch.setenv("XTS_DSPARK_DRAFT_GAMMA", "4")
    assert sb.resolve_draft_gamma(cfg, 11) == 4
    monkeypatch.setenv("XTS_DSPARK_SUPERBLOCK", "0")
    assert sb.resolve_draft_gamma(cfg, 11) is None

    monkeypatch.setenv("XTS_DSPARK_SUPERBLOCK", "1")
    monkeypatch.delenv("XTS_DSPARK_DRAFT_GAMMA", raising=False)
    worker = types.SimpleNamespace(_xts_draft_gamma=5, _xts_verify_gamma=11)
    bs, V = 2, 16
    prop = _Proposal(
        draft_block_ids=torch.tensor([[10, 0, 0, 0, 0], [20, 0, 0, 0, 0]]),
        draft_block=_DraftBlock(
            draft_tokens=torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]),
            corrected_logits=torch.randn((bs, 5, V), dtype=torch.bfloat16),
            greedy_mask=torch.tensor([False, True]),
            temperatures=torch.tensor([0.6, 1.0]),
        ),
        draft_hidden=None,
        confidence=torch.full((bs, 5), 0.8, dtype=torch.float32),
    )
    wide_prop, wide_conf, dg = sb.widen_proposal(worker, prop, prop.confidence, bs)
    assert dg == 5
    assert wide_prop.draft_block.draft_tokens.shape == (2, 11)
    assert wide_prop.draft_block.draft_tokens[:, :5].tolist() == [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]
    assert torch.all(wide_prop.draft_block.draft_tokens[:, 5:] == 0)
    assert wide_conf.shape == (2, 11)
    assert torch.all(wide_conf[:, 5:] == 0.0)
    cl_w = wide_prop.draft_block.corrected_logits
    assert cl_w.shape == (2, 11, V)
    probs_ext = torch.softmax(cl_w[:, 5:, :].float(), dim=-1)
    assert torch.isfinite(probs_ext).all()
    assert torch.allclose(probs_ext[:, :, 0], torch.ones((2, 6)))

    # Compact capture bucket pruning avoids capturing giant 48/96/192 tiers.
    pruned = sb.filter_superblock_capture_buckets(
        buckets=[12, 24, 48, 96, 192],
        capture_bs=[1, 2, 4],
        captured_req_width=12,
        extra_tiers=[4, 6, 8, 12, 16, 20, 24, 28, 32],
        draft_hf_config=cfg,
    )
    assert pruned == [4, 6, 8, 12, 16, 20, 24, 28, 32]


def test_superblock_tp2_sync_and_fail_closed(monkeypatch) -> None:
    sb = _load_mod("dspark_superblock", REPO_ROOT / "cuda" / "a100" / "dspark_superblock.py")
    sb.reset_superblock_state()

    sent_val = [0]

    def _broadcast(tensor, src, group):
        if group == "cpu_r0":
            sent_val[0] = int(tensor[0].item())
        else:
            tensor[0] = sent_val[0]

    monkeypatch.setattr(torch.distributed, "broadcast", _broadcast)

    worker = types.SimpleNamespace(_xts_draft_gamma=5, _xts_verify_gamma=11)
    sb.record_gpu_superblock_hit_async(torch.tensor([False] * 6 + [True, False]), min_col=6, tp_rank=0)
    sb.update_superblock_tier_hint(
        worker, 1, tp_group=types.SimpleNamespace(world_size=2, cpu_group="cpu_r0", ranks=[0, 1]), tp_rank=0
    )
    assert sb.get_tier_hint() == 12 and sb.get_max_req_keep() == 11

    sb.update_superblock_tier_hint(
        worker, 1, tp_group=types.SimpleNamespace(world_size=2, cpu_group="cpu_r1", ranks=[0, 1]), tp_rank=1
    )
    assert sb.get_tier_hint() == 12 and sb.get_max_req_keep() == 11

    # Missing cpu_group fails closed to base tier (6) on all ranks -> zero deadlock risk.
    sb.record_gpu_superblock_hit_async(torch.tensor([True] * 11), min_col=6, tp_rank=0)
    sb.update_superblock_tier_hint(
        worker, 1, tp_group=types.SimpleNamespace(world_size=2, cpu_group=None, ranks=[0, 1]), tp_rank=0
    )
    assert sb.get_tier_hint() == 6 and sb.get_max_req_keep() == 5


def test_draft_lmhead_nvfp4_4over6_quality_and_dispatch() -> None:
    lm = _load_mod("dspark_draft_lmhead", REPO_ROOT / "cuda" / "a100" / "dspark_draft_lmhead.py")
    torch.manual_seed(7)
    for dist_name, w in [
        ("gaussian", torch.randn((128, 256), dtype=torch.float32) * 0.05),
        ("heavy_tail", torch.randn((128, 256), dtype=torch.float32) * 0.04 + (torch.rand((128, 256)) > 0.995).float() * 0.8),
    ]:
        q6, sf6, gs6 = lm.quantize_2d_to_nvfp4_4over6(w, err_mode="off")
        q46, sf46, gs46 = lm.quantize_2d_to_nvfp4_4over6(w, err_mode="mse")
        assert q46.shape == (128, 128) and q46.dtype == torch.uint8
        assert sf46.shape == (128, 16) and sf46.dtype == torch.float8_e4m3fn
        w6 = lm.dequantize_nvfp4_2d(q6, sf6, gs6)
        w46 = lm.dequantize_nvfp4_2d(q46, sf46, gs46)
        mse6 = (w - w6).square().mean().item()
        mse46 = (w - w46).square().mean().item()
        cos46 = torch.nn.functional.cosine_similarity(w.flatten(), w46.flatten(), dim=0).item()
        assert mse46 <= mse6 + 1e-12, f"{dist_name}: mse46={mse46} > mse6={mse6}"
        assert cos46 > 0.985, f"{dist_name}: cos46={cos46}"

    orig_w = torch.randn((64, 128), dtype=torch.bfloat16)
    orig_snapshot = orig_w.clone()
    head = types.SimpleNamespace(weight=orig_w)
    assert lm.project_draft_lm_head(torch.randn((2, 128), dtype=torch.bfloat16), head) is None
    head._xts_draft_nvfp4_head = lambda h: h[:, :64] + 1.0
    out = lm.project_draft_lm_head(torch.zeros((2, 128), dtype=torch.bfloat16), head)
    assert out is not None and out.shape == (2, 64) and torch.all(out == 1.0)
    assert torch.equal(head.weight, orig_snapshot)


def test_patch_sglang_a100_and_deploy_integrity() -> None:
    patcher_path = REPO_ROOT / "cuda" / "a100" / "patch_sglang_a100.py"
    deploy_path = REPO_ROOT / "cuda" / "a100" / "deploy_a100.py"
    for p in (
        REPO_ROOT / "cuda" / "a100" / "dspark_recall.py",
        REPO_ROOT / "cuda" / "a100" / "dspark_superblock.py",
        REPO_ROOT / "cuda" / "a100" / "dspark_adaptive.py",
        REPO_ROOT / "cuda" / "a100" / "dspark_draft_lmhead.py",
        patcher_path,
        deploy_path,
    ):
        py_compile.compile(str(p), doraise=True)

    psa = _load_mod("patch_sglang_a100", patcher_path)
    names = [e.name for e in psa.PATCHES]
    markers = [e.marker for e in psa.PATCHES]
    assert len(names) == len(set(names)), "Duplicate PatchEntry names"
    assert len(markers) == len(set(markers)), "Duplicate PatchEntry markers"
    assert "dspark_draft_lmhead_attach" in names
    assert "dspark_worker_v2_phase4_superblock_and_stochastic_recall" in names

    dep = _load_mod("deploy_a100", deploy_path)
    assert "dspark_superblock.py" in dep.SGLANG_FILE_MAP
    assert "dspark_draft_lmhead.py" in dep.SGLANG_FILE_MAP
    assert dep.COMMON_DEPLOY_TARGETS, "COMMON_DEPLOY_TARGETS must not be empty"
    for remote_rel, local_path in dep.COMMON_DEPLOY_TARGETS:
        assert local_path.is_file(), f"Missing local deploy source for {remote_rel}: {local_path}"
