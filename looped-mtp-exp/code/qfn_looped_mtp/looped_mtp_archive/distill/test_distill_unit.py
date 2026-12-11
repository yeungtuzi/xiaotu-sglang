#!/usr/bin/env python3
"""Lightweight unit tests for Phase 2 distillation components."""

from __future__ import annotations

import pathlib
import sys

DISTILL_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(DISTILL_DIR))

import torch
import torch.nn.functional as F

from model_trainable_mtp import (
    GemmaRMSNorm,
    GroupedGemmaRMSNorm,
    TrainableGatedResidual,
    TrainableMTPSelfQuery,
    TrainableMTPStickBreakingGate,
    TrainableMTPLoopConfig,
    TrainableQwen4ExpMTP,
)
from step1_extract_teacher import (
    HS_BIN_SENTINEL,
    _align_teacher_top_logprobs,
    _load_hidden_states_tensor,
    format_disk_budget_report,
)
from step2_train_looped_mtp_ddp import (
    _build_sample_weights,
    _chunked_fused_step_kl,
    _chunked_logits_mix_kl,
    _chunked_probs_mix_kl,
    _chunked_topm_kl_from_features,
    _FP32MasterAdamW,
    _load_shards,
    _parse_source_weights,
    evaluate_validation,
)
from step3_stitch_and_verify import _get_ancestor_pids, _is_target_sglang_cmd


def test_math_and_grad() -> None:
    torch.manual_seed(0)
    cfg = {
        "hidden_size": 32,
        "hc_count": 4,
        "hc_lowrank": 8,
        "vocab_size": 64,
        "rms_norm_eps": 1e-6,
        "head_dim": 16,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "moe_intermediate_size": 16,
        "shared_expert_intermediate_size": 16,
        "num_experts": 6,
        "num_experts_per_tok": 2,
        "norm_topk_prob": True,
        "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0},
    }
    lcfg = TrainableMTPLoopConfig(
        steps=3,
        mode="dense_shared",
        gate_type="dynamic_sb",
        use_self_query=True,
        self_query_rank=8,
        mix_mode="hidden",
        halt_bias_init=2.0,
    )
    m = TrainableQwen4ExpMTP(cfg, lcfg, dtype=torch.float32)
    with torch.no_grad():
        m.lm_head_weight.normal_(0, 0.02)
        m.embed_tokens.weight.normal_(0, 0.02)
        # Non-zero up weight so Self-Query receives gradients
        m.mtp_self_query.up.weight.normal_(0, 0.05)

    B, T = 1, 6
    toks = torch.randint(0, 64, (B, T))
    hc_prev = torch.randn(B, T, 4 * 32)
    pos = torch.arange(T).unsqueeze(0)

    out1 = m.forward_one_draft_step(toks, hc_prev, pos)
    assert out1["q_weights"].shape == (B, T, 3)
    assert torch.allclose(
        out1["q_weights"].sum(dim=-1), torch.ones(B, T), atol=1e-5
    )

    # K=2 step with cached step-1 KV
    out2 = m.forward_one_draft_step(
        toks, out1["hc_out"], pos + 1, past_kv_step1=out1["cur_kv"], chain_kv_list=[]
    )
    # K=3 step with step-1 KV + step-2 chain KV
    out3 = m.forward_one_draft_step(
        toks,
        out2["hc_out"],
        pos + 2,
        past_kv_step1=out1["cur_kv"],
        chain_kv_list=[out2["cur_kv"]],
    )
    loss = out1["f_mix"].square().mean() + out2["f_mix"].square().mean() + out3["f_mix"].square().mean()
    loss.backward()

    # Verify embed/lm_head remain frozen while Self-Query and Halt Gate receive finite grads
    assert m.embed_tokens.weight.grad is None
    assert m.lm_head_weight.grad is None
    assert m.mtp_self_query.down.weight.grad is not None and torch.isfinite(m.mtp_self_query.down.weight.grad).all()
    assert m.mtp_halt_gate.proj.bias.grad is not None and torch.isfinite(m.mtp_halt_gate.proj.bias.grad).all()
    # Verify per-branch norm matches explicit slice computation
    gn = GroupedGemmaRMSNorm(4, 32, dtype=torch.float32)
    x_test = torch.randn(2, 128)
    y_gn = gn(x_test).view(2, 4, 32)
    for b in range(4):
        single = GemmaRMSNorm(32, dtype=torch.float32)
        with torch.no_grad():
            single.weight.copy_(gn.weight.view(4, 32)[b])
        assert torch.allclose(y_gn[:, b], single(x_test.view(2, 4, 32)[:, b]), atol=1e-5)

    budget = format_disk_budget_report(10240, 10, 64)
    assert budget["bytes_per_token_topK_only"] == 388
    assert budget["bytes_per_token_full_bf16_hc"] == 20868
    test_step3_process_matching()
    test_fused_kl_and_diagnostics()
    test_fp32_master_and_freeze_modes()
    test_source_weights_and_epoch_eval()
    test_tier_b_extraction_and_shard_loading()
    print("DISTILL_UNIT_TESTS_PASSED", flush=True)


def test_tier_b_extraction_and_shard_loading() -> None:
    import tempfile
    import numpy as np

    with tempfile.TemporaryDirectory() as td:
        tmp_dir = pathlib.Path(td)

        # 1) Binary BF16 hidden_states round-trip & automatic temp file unlink (float sentinel format)
        hs_ref = torch.randn(10, 128, dtype=torch.bfloat16)
        bin_p = tmp_dir / "req_0.bf16"
        hs_ref.contiguous().view(torch.uint8).numpy().tofile(str(bin_p))
        sentinel = [HS_BIN_SENTINEL, 10.0, 128.0] + [float(b) for b in str(bin_p).encode("utf-8")]
        hs_loaded = _load_hidden_states_tensor(
            [sentinel],
            expected_len=10,
            hc_dim=128,
        )
        assert torch.equal(hs_ref, hs_loaded)
        assert not bin_p.exists(), "Temp .bf16 file should be unlinked after load"

        # 2) _align_teacher_top_logprobs parity: lp_start=0 vs lp_start=prompt_len-1
        L, K, P = 12, 4, 5
        full_in_top = [None] + [[(-0.1 * (j + 1), t * 10 + j, "") for j in range(K)] for t in range(1, L)]
        out_top = [[(-0.2 * (j + 1), 900 + j, "") for j in range(K)]]
        lp_start = P - 1
        tail_in_top = [None] + full_in_top[lp_start + 1 :]
        ids_full, lps_full = _align_teacher_top_logprobs(full_in_top, out_top, L, K, lp_start=0)
        ids_tail, lps_tail = _align_teacher_top_logprobs(tail_in_top, out_top, L, K, lp_start=lp_start)
        assert torch.equal(ids_full[lp_start:], ids_tail[lp_start:])
        assert torch.equal(lps_full[lp_start:], lps_tail[lp_start:])

        # 3) _load_shards file-level sharding vs sample-level fallback
        shard_dir = tmp_dir / "shards"
        shard_dir.mkdir()
        for r in range(2):
            for s_idx in range(4):
                p = shard_dir / f"shard_r{r}_{s_idx:05d}.pt"
                torch.save(
                    {
                        "samples": [
                            {"idx": r * 100 + s_idx, "hc_hidden_states": torch.zeros(2, 4, dtype=torch.bfloat16)}
                        ]
                    },
                    str(p),
                )
        # 8 files >= world_size=4 -> file-level interleaved (2 files per rank)
        r0 = _load_shards(shard_dir, rank=0, world_size=4)
        r1 = _load_shards(shard_dir, rank=1, world_size=4)
        r2 = _load_shards(shard_dir, rank=2, world_size=4)
        r3 = _load_shards(shard_dir, rank=3, world_size=4)
        all_idxs = [x["idx"] for x in r0 + r1 + r2 + r3]
        assert len(r0) == 2 and len(r1) == 2 and len(r2) == 2 and len(r3) == 2
        assert sorted(all_idxs) == [0, 1, 2, 3, 100, 101, 102, 103]

        # Sample-level fallback when fewer shards than world_size (2 files < world_size=4)
        small_dir = tmp_dir / "small"
        small_dir.mkdir()
        torch.save({"samples": [{"idx": i, "hc_hidden_states": torch.zeros(1, 4)} for i in range(4)]}, str(small_dir / "shard_00000.pt"))
        sr0 = _load_shards(small_dir, rank=0, world_size=4)
        sr3 = _load_shards(small_dir, rank=3, world_size=4)
        assert [x["idx"] for x in sr0] == [0] and [x["idx"] for x in sr3] == [3]

        # 4) TrainableQwen4ExpMTP.from_config_only creates identical parameter structure
        cfg_file = tmp_dir / "config.json"
        cfg_file.write_text(
            '{"hidden_size": 32, "hc_count": 4, "hc_lowrank": 8, "vocab_size": 64, '
            '"rms_norm_eps": 1e-6, "head_dim": 16, "num_attention_heads": 4, '
            '"num_key_value_heads": 2, "moe_intermediate_size": 16, '
            '"shared_expert_intermediate_size": 16, "num_experts": 6, '
            '"num_experts_per_tok": 2, "norm_topk_prob": true, '
            '"rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0}}',
            encoding="utf-8",
        )
        lcfg_t = TrainableMTPLoopConfig(steps=2, mode="full", gate_type="dynamic_sb", use_self_query=True, self_query_rank=8)
        m_skel = TrainableQwen4ExpMTP.from_config_only(tmp_dir, lcfg_t)
        assert dict(m_skel.named_parameters())["mtp_self_query.up.weight"].shape == (32, 8)


def test_source_weights_and_epoch_eval() -> None:
    import random

    w1 = _parse_source_weights("dsh_real=2.5,codeforces-cots=1.5")
    assert w1 == {"dsh_real": 2.5, "codeforces-cots": 1.5}, w1
    w2 = _parse_source_weights('{"dsh_real": 3.0, "gsm8k": 0.5}')
    assert w2 == {"dsh_real": 3.0, "gsm8k": 0.5}, w2
    assert _parse_source_weights(None) == {}

    samples = [{"source": "dsh_real", "category": "multiturn"}] + [
        {"source": "gsm8k", "category": "math"} for _ in range(9)
    ]
    sw = _build_sample_weights(samples, {"dsh_real": 9.0})
    assert sw is not None and sw[0] == 9.0 and all(x == 1.0 for x in sw[1:])
    rng = random.Random(123)
    draws = rng.choices(range(len(samples)), weights=sw, k=2000)
    frac_dsh = sum(1 for i in draws if i == 0) / 2000.0
    assert 0.42 <= frac_dsh <= 0.58, f"Expected ~0.50, got {frac_dsh}"


def test_fp32_master_and_freeze_modes() -> None:
    # 1) BF16 parameter underflow proof: plain BF16 SGD/AdamW vs _FP32MasterAdamW at tiny lr=5e-6
    w_bf16 = torch.nn.Parameter(torch.ones((16, 16), dtype=torch.bfloat16))
    w_init = w_bf16.detach().clone()
    opt = _FP32MasterAdamW([{"params": [w_bf16], "lr": 5e-6, "weight_decay": 0.0}])
    for _ in range(50):
        opt.zero_grad()
        w_bf16.grad = torch.ones_like(w_bf16) * 0.5
        gn = opt.step_with_clip(1.0)
        assert gn > 0.0
    # Wait: BF16 at 1.0 has ULP = 2^-7 = 0.0078125; with 50 steps * 5e-6 = 0.00025 < 0.0039,
    # test that 1000 steps of tiny lr=5e-6 smoothly cross BF16 ULP whereas single-step bf16 truncated!
    for _ in range(950):
        opt.zero_grad()
        w_bf16.grad = torch.ones_like(w_bf16) * 0.5
        opt.step_with_clip(1.0)
    assert float((w_bf16 - w_init).abs().mean().item()) > 0.003, (
        "FP32 master AdamW failed to accumulate tiny BF16 updates"
    )

    # 2) freeze_base & freeze_router param group counts
    cfg = {
        "hidden_size": 32,
        "hc_count": 4,
        "hc_lowrank": 8,
        "vocab_size": 64,
        "rms_norm_eps": 1e-6,
        "head_dim": 16,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "moe_intermediate_size": 16,
        "shared_expert_intermediate_size": 16,
        "num_experts": 6,
        "num_experts_per_tok": 2,
        "norm_topk_prob": True,
        "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0},
    }
    lcfg = TrainableMTPLoopConfig(
        steps=2, mode="full", gate_type="dynamic_sb", use_self_query=True, self_query_rank=8, mix_mode="probs"
    )
    m = TrainableQwen4ExpMTP(cfg, lcfg, dtype=torch.bfloat16)
    np_fb, bp_fb, _ = m.trainable_parameter_groups(freeze_base=True)
    assert len(bp_fb) == 0 and len(np_fb) > 0
    np_fr, bp_fr, frozen_fr = m.trainable_parameter_groups(
        freeze_routed_experts=True, freeze_router=True
    )
    assert len(bp_fr) > 0 and len(np_fr) == len(np_fb)
    assert any(".mlp.gate.weight" in n for n in frozen_fr)
    assert any(".mlp.shared_expert_gate.weight" in n for n in frozen_fr)

    # 3) aux_reconsider_weight gradient check through checkpointed _chunked_fused_step_kl
    f0 = torch.randn(6, 16, requires_grad=True)
    f1 = torch.randn(6, 16, requires_grad=True)
    q = torch.tensor([[0.999, 0.001]] * 6, dtype=torch.float32)  # nearly zero weight on r=1
    w = torch.randn(32, 16) * 0.1
    tid = torch.randint(0, 32, (6, 4))
    tlp = torch.log_softmax(torch.randn(6, 4), dim=-1)
    kres = _chunked_fused_step_kl(
        [f0, f1], f0, q, w, tid, tlp, mix_mode="probs", target_r_count=2,
        chunk_tokens=3, use_checkpoint=True, collect_diagnostics=False,
    )
    loss = kres["kl_reconsider_sum"] * 0.25
    loss.backward()
    assert f1.grad is not None and f1.grad.abs().sum().item() > 0.1
    assert f0.grad is None or f0.grad.abs().sum().item() == 0.0


def test_fused_kl_and_diagnostics() -> None:
    from types import SimpleNamespace

    torch.manual_seed(7)
    N, H, V, M = 10, 16, 32, 4
    lm_head_w = torch.randn(V, H, dtype=torch.float32) * 0.1
    base_f0 = torch.randn(N, H, dtype=torch.float32)
    base_f1 = torch.randn(N, H, dtype=torch.float32)
    q_logits = torch.randn(N, 2, dtype=torch.float32)
    top_ids = torch.randint(0, V, (N, M), dtype=torch.long)
    top_lps = torch.log_softmax(torch.randn(N, M, dtype=torch.float32), dim=-1)

    for mode in ("hidden", "logits", "probs"):
        grads_nockpt = []
        grads_ckpt = []
        for use_ckpt in (False, True):
            f0 = base_f0.clone().detach().requires_grad_(True)
            f1 = base_f1.clone().detach().requires_grad_(True)
            ql = q_logits.clone().detach().requires_grad_(True)
            q_k = torch.softmax(ql, dim=-1)
            f_mix = q_k[:, 0:1] * f0 + q_k[:, 1:2] * f1
            res = _chunked_fused_step_kl(
                [f0, f1],
                f_mix,
                q_k,
                lm_head_w,
                top_ids,
                top_lps,
                mix_mode=mode,
                target_r_count=2,
                chunk_tokens=4,
                use_checkpoint=use_ckpt,
                collect_diagnostics=True,
            )
            # Compare against legacy reference implementations
            ref_r = 0.0
            for r_idx, fr in enumerate((f0.detach(), f1.detach())):
                for s in range(0, N, 4):
                    e = min(s + 4, N)
                    lp_r = F.log_softmax(F.linear(fr[s:e], lm_head_w), dim=-1)
                    pt = torch.exp(top_lps[s:e])
                    pt = pt / pt.sum(-1, keepdim=True)
                    kt = (pt * (torch.log(pt.clamp_min(1e-9)) - lp_r.gather(-1, top_ids[s:e]))).sum(-1)
                    ref_r = ref_r + float((q_k[s:e, r_idx].detach() * kt).sum().item())
            if mode == "probs":
                ref_m, _ = _chunked_probs_mix_kl([f0.detach(), f1.detach()], q_k.detach(), lm_head_w, top_ids, top_lps, 4)
            elif mode == "logits":
                ref_m, _ = _chunked_logits_mix_kl([f0.detach(), f1.detach()], q_k.detach(), lm_head_w, top_ids, top_lps, 4)
            else:
                ref_m, _ = _chunked_topm_kl_from_features(f_mix.detach(), lm_head_w, top_ids, top_lps, 4)
            assert abs(float(res["kl_rounds_sum"].item()) - ref_r) < 1e-4
            assert abs(float(res["kl_mix_sum"].item()) - float(ref_m.item())) < 1e-4

            loss = res["kl_rounds_sum"] + 0.7 * res["kl_mix_sum"]
            loss.backward()
            bucket = grads_ckpt if use_ckpt else grads_nockpt
            bucket.extend([f0.grad.clone(), f1.grad.clone(), ql.grad.clone()])

        for g0, g1 in zip(grads_nockpt, grads_ckpt):
            assert torch.allclose(g0, g1, atol=1e-5, rtol=1e-4)

    # Craft exact logits via identity lm_head (H=4, V=4) to verify rescued / broken / top2 counts:
    # token 0 (gt=1): r0 pred=0 (wrong), r1 pred=1 (large) -> probs mix pred=1 (RESCUED!)
    # token 1 (gt=0): r0 pred=0 (weak), r1 pred=2 (huge) + index=1 runner-up -> probs mix top2=[2, 1] (BROKEN & missed Top2)
    # token 2 (gt=3): r0 pred=2, r1 pred=2, top2=[2, 3]     -> Top1 miss, Top2 HIT!
    eye_w = torch.eye(4, dtype=torch.float32)
    c_f0 = torch.tensor(
        [
            [3.0, 0.0, 0.0, 0.0],
            [2.0, 1.5, 0.0, 0.0],
            [0.0, 0.0, 4.0, 3.0],
        ],
        dtype=torch.float32,
    )
    c_f1 = torch.tensor(
        [
            [0.0, 8.0, 0.0, 0.0],
            [0.0, 7.5, 8.0, 0.0],
            [0.0, 0.0, 4.0, 3.0],
        ],
        dtype=torch.float32,
    )
    c_q = torch.tensor([[0.3, 0.7], [0.4, 0.6], [0.9, 0.1]], dtype=torch.float32)
    c_tid = torch.tensor([[1, 0], [0, 2], [3, 2]], dtype=torch.long)
    c_tlp = torch.log_softmax(torch.tensor([[2.0, 1.0], [2.0, 1.0], [2.0, 1.0]]), dim=-1)
    c_res = _chunked_fused_step_kl(
        [c_f0, c_f1],
        c_q[:, 0:1] * c_f0 + c_q[:, 1:2] * c_f1,
        c_q,
        eye_w,
        c_tid,
        c_tlp,
        mix_mode="probs",
        target_r_count=2,
        chunk_tokens=2,
        use_checkpoint=False,
        collect_diagnostics=True,
    )
    assert c_res["round_hits"] == [1.0, 1.0], c_res
    assert c_res["mix_hits"] == 1.0, c_res
    assert c_res["mix_top2_hits"] == 2.0, c_res  # tok0 exact + tok2 top2 hit; tok1 top2=[2, 1] misses gt=0
    assert c_res["rescued"] == 1.0, c_res
    assert c_res["broken"] == 1.0, c_res
    assert abs(c_res["q_rec_wrong_sum"] - (0.7 + 0.1)) < 1e-5
    assert c_res["r0_wrong_cnt"] == 2.0
    assert abs(c_res["q_rec_right_sum"] - 0.6) < 1e-5
    assert c_res["r0_right_cnt"] == 1.0

    # End-to-end tiny evaluate_validation(K=4, R=2, full, probs) check
    cfg = {
        "hidden_size": 32,
        "hc_count": 4,
        "hc_lowrank": 8,
        "vocab_size": 64,
        "rms_norm_eps": 1e-6,
        "head_dim": 16,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "moe_intermediate_size": 16,
        "shared_expert_intermediate_size": 16,
        "num_experts": 6,
        "num_experts_per_tok": 2,
        "norm_topk_prob": True,
        "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0},
    }
    lcfg = TrainableMTPLoopConfig(
        steps=2,
        mode="full",
        gate_type="dynamic_sb",
        use_self_query=True,
        self_query_rank=8,
        mix_mode="probs",
        halt_bias_init=2.0,
    )
    tiny_m = TrainableQwen4ExpMTP(cfg, lcfg, dtype=torch.float32)
    sample = {
        "input_ids": torch.randint(0, 64, (14,), dtype=torch.int32),
        "hc_hidden_states": torch.randn(14, 4 * 32, dtype=torch.bfloat16),
        "teacher_top_ids": torch.randint(0, 64, (14, 4), dtype=torch.int32),
        "teacher_top_logprobs": torch.log_softmax(torch.randn(14, 4), dim=-1).to(torch.float16),
        "prompt_len": 4,
    }
    tiny_args = SimpleNamespace(
        num_draft_steps=4,
        loop_steps=2,
        step_weights=[1.0, 0.85, 0.72, 0.60],
        alpha=0.7,
        mix_mode="probs",
        kl_chunk_tokens=8,
    )
    vstat = evaluate_validation(tiny_m, [sample], torch.device("cpu"), 0, 1, tiny_args)
    for k in (
        "acc_r0",
        "acc_r1",
        "acc_per_round",
        "acc_mix",
        "acc_top2_mix",
        "sim_gamma_r0",
        "sim_gamma_per_round",
        "sim_gamma_mix",
        "rescued_per_k",
        "broken_per_k",
        "rescued_total",
        "broken_total",
        "net_rescued_total",
        "rescue_rate",
        "break_rate",
        "mean_q_reconsider_on_r0_wrong",
        "mean_q_reconsider_on_r0_right",
    ):
        assert k in vstat, f"Missing key {k} in {vstat}"
    assert len(vstat["acc_r0"]) == 4 and len(vstat["acc_r1"]) == 4
    assert len(vstat["acc_per_round"]) == 2 and len(vstat["sim_gamma_per_round"]) == 2


def test_step3_process_matching() -> None:
    import os

    ancestors = _get_ancestor_pids()
    assert os.getpid() in ancestors
    assert not _is_target_sglang_cmd(
        "python3.10 -u /h/looped_mtp/distill/step3_stitch_and_verify.py --port 31004",
        31004,
    )
    assert not _is_target_sglang_cmd(
        "bash -lc python3.10 /h/looped_mtp/distill/step3_stitch_and_verify.py --port 31004",
        31004,
    )
    assert _is_target_sglang_cmd(
        "python3.10 -u -m sglang.launch_server --model-path /data/models/x --port 31004",
        31004,
    )
    assert not _is_target_sglang_cmd(
        "python3.10 -u -m sglang.launch_server --model-path /data/models/x --port 31005",
        31004,
    )
    assert _is_target_sglang_cmd("sglang::scheduler_TP0", 31004)
    assert _is_target_sglang_cmd("sglang::detokenizer", 31004)
    assert _is_target_sglang_cmd("bash /h/looped_mtp/launch_tp2_exp.sh", 31004)


if __name__ == "__main__":
    test_math_and_grad()
