#!/usr/bin/env python3
"""Unit tests for Phase 4 Looped MTP trainable operators, export, and ZeRO-1 optimizer."""

from __future__ import annotations

import json
import os
import pathlib
import sys
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

THIS_DIR = pathlib.Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from model_trainable_mtp import TrainableMTPLoopConfig, TrainableQwen4ExpMoE, TrainableQwen4ExpMTP
from quantize_mtp_mxfp4 import convert_bf16_mtp_to_mxfp4
from step2_train_looped_mtp_ddp import (
    _ShardedFP32MasterAdamW,
    _chunked_fused_step_kl,
    _load_shards,
    parse_args,
)


def _mini_text_cfg() -> dict:
    return {
        "hidden_size": 128,
        "hc_count": 4,
        "hc_lowrank": 8,
        "vocab_size": 256,
        "rms_norm_eps": 1e-6,
        "head_dim": 32,
        "partial_rotary_factor": 0.25,
        "rope_theta": 1000000.0,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "moe_intermediate_size": 64,
        "shared_expert_intermediate_size": 64,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "norm_topk_prob": True,
    }


def _copy_matching_weights(src: torch.nn.Module, dst: torch.nn.Module) -> None:
    src_sd = src.state_dict()
    dst_sd = dst.state_dict()
    with torch.no_grad():
        for k, v in dst_sd.items():
            if k in src_sd and src_sd[k].shape == v.shape:
                v.copy_(src_sd[k])


def test_zero_init_identity() -> None:
    torch.manual_seed(1234)
    cfg = _mini_text_cfg()
    B, T = 2, 10
    tok = torch.randint(0, cfg["vocab_size"], (B, T))
    hc = torch.randn(B, T, cfg["hc_count"] * cfg["hidden_size"], dtype=torch.bfloat16) * 0.2
    pos = torch.arange(T, dtype=torch.long).unsqueeze(0).expand(B, T)

    # 1) dual_full vs full zero-init identity
    c_full = TrainableMTPLoopConfig(steps=2, mode="full", gate_type="dynamic_sb", use_self_query=True, self_query_rank=32)
    c_dual = TrainableMTPLoopConfig(
        steps=2,
        mode="dual_full",
        gate_type="dynamic_sb",
        use_self_query=True,
        self_query_rank=32,
        round_ffn_size=128,
        round_ffn_layers=1,
        round_attn_lora_rank=16,
    )
    m_full = TrainableQwen4ExpMTP(cfg, c_full, dtype=torch.bfloat16).eval()
    m_dual = TrainableQwen4ExpMTP(cfg, c_dual, dtype=torch.bfloat16).eval()
    _copy_matching_weights(m_full, m_dual)
    with torch.no_grad():
        o_full = m_full.forward_one_draft_step(tok, hc, pos)
        o_dual = m_dual.forward_one_draft_step(tok, hc, pos)
    for k in ("hc_out", "f_mix", "q_weights"):
        diff = (o_full[k].float() - o_dual[k].float()).abs().max().item()
        assert diff <= 1e-6, f"dual_full zero-init mismatch on {k}: {diff}"

    # 2) dense_heavy_ffn (2 layers): zero-init Round-2 delta == 0 (exact hc_1 == hc_0 identity)
    c_dhf = TrainableMTPLoopConfig(
        steps=2,
        mode="dense_heavy_ffn",
        gate_type="dynamic_sb",
        use_self_query=True,
        self_query_rank=32,
        round_ffn_size=128,
        round_ffn_layers=2,
    )
    m_dhf = TrainableQwen4ExpMTP(cfg, c_dhf, dtype=torch.bfloat16).eval()
    _copy_matching_weights(m_full, m_dhf)
    with torch.no_grad():
        o_dhf = m_dhf.forward_one_draft_step(tok, hc, pos)
    diff_dhf = (o_dhf["f_rounds"][1].float() - o_dhf["f_rounds"][0].float()).abs().max().item()
    assert diff_dhf == 0.0, f"dense_heavy_ffn zero-cliff mismatch: {diff_dhf}"

    # 3) dense_heavy_attn (2 layers + LoRA with zero out_scale): exact zero-cliff hc_1 == hc_0 identity
    c_dha = TrainableMTPLoopConfig(
        steps=2,
        mode="dense_heavy_attn",
        gate_type="dynamic_sb",
        use_self_query=True,
        self_query_rank=32,
        round_ffn_size=128,
        round_ffn_layers=2,
        round_attn_lora_rank=16,
    )
    m_dha = TrainableQwen4ExpMTP(cfg, c_dha, dtype=torch.bfloat16).eval()
    _copy_matching_weights(m_full, m_dha)
    with torch.no_grad():
        o_dha = m_dha.forward_one_draft_step(tok, hc, pos)
    assert torch.isfinite(o_dha["f_mix"]).all()
    diff_dha = (o_dha["f_rounds"][1].float() - o_dha["f_rounds"][0].float()).abs().max().item()
    assert diff_dha == 0.0, f"dense_heavy_attn zero-cliff mismatch: {diff_dha}"
    print("[PASS] test_zero_init_identity", flush=True)


def test_gradient_flow_step1_and_step2_and_3tier_groups() -> None:
    torch.manual_seed(456)
    cfg = _mini_text_cfg()
    for mode, ffn_layers in (("dual_full", 1), ("dense_heavy_attn", 2)):
        loop_cfg = TrainableMTPLoopConfig(
            steps=2,
            mode=mode,
            gate_type="dynamic_sb",
            use_self_query=True,
            self_query_rank=32,
            round_ffn_size=128,
            round_ffn_layers=ffn_layers,
            round_attn_lora_rank=16,
        )
        m = TrainableQwen4ExpMTP(cfg, loop_cfg, dtype=torch.bfloat16).train()
        new_n, base_n, exp_n, frozen_n = m.trainable_parameter_groups_3tier(
            freeze_routed_experts=False, freeze_base=False, freeze_router=False
        )
        assert set(frozen_n) == {"embed_tokens.weight", "lm_head_weight"}
        total_p = sum(p.numel() for p in m.parameters())
        grouped_p = (
            sum(p.numel() for _, p in new_n)
            + sum(p.numel() for _, p in base_n)
            + sum(p.numel() for _, p in exp_n)
            + sum(
                p.numel()
                for n, p in m.named_parameters()
                if n in ("embed_tokens.weight", "lm_head_weight")
            )
        )
        assert grouped_p == total_p, f"{mode}: param count mismatch {grouped_p} vs {total_p}"
        assert len(exp_n) == cfg["num_experts"] * 3

        tier_specs = [
            ("base", base_n, 1e-3, 0.01),
            ("experts", exp_n, 1e-3, 0.01),
            ("new", new_n, 2e-2, 0.01),
        ]
        opt = _ShardedFP32MasterAdamW(
            tier_specs, rank=0, world_size=1, device=torch.device("cpu"), sharded=False
        )

        B, T = 2, 12
        tok = torch.randint(0, cfg["vocab_size"], (B, T))
        hc = torch.randn(B, T, cfg["hc_count"] * cfg["hidden_size"], dtype=torch.bfloat16) * 0.25
        pos = torch.arange(T, dtype=torch.long).unsqueeze(0).expand(B, T)
        target = torch.randn(B, T, cfg["hidden_size"], dtype=torch.float32) * 0.1

        # Step 1: output blocks down_proj (and out_scale for dense_heavy_attn, else q_up/o_up) receive gradients
        opt.zero_grad(set_to_none=True)
        out1 = m.forward_one_draft_step(tok, hc, pos)
        loss1 = (out1["f_mix"].float() - target).square().mean()
        loss1.backward()
        assert m.mtp_round_ffns[0].down_proj.weight.grad.abs().sum().item() > 0.0
        assert m.mtp_self_query.up.weight.grad.abs().sum().item() > 0.0
        if mode == "dense_heavy_attn":
            assert m.mtp_round_attn_lora.out_scale.grad.abs().sum().item() > 0.0
            assert "mtp_round_attn_lora.out_scale" in {n for n, _ in new_n}
        else:
            assert m.mtp_round_attn_lora.q_up.weight.grad.abs().sum().item() > 0.0
            assert m.mtp_round_attn_lora.o_up.weight.grad.abs().sum().item() > 0.0
        exp_grad_nz = sum(
            1
            for _, p in exp_n
            if p.grad is not None and p.grad.abs().sum().item() > 0.0
        )
        assert exp_grad_nz > 0, f"{mode}: routed experts received no gradient"
        gn1 = opt.step_with_clip(1.0)
        assert gn1 > 0.0

        # Step 2: once down_proj/out_scale are non-zero, q_up/o_up (and gate_proj/up_proj) receive gradients
        opt.zero_grad(set_to_none=True)
        out2 = m.forward_one_draft_step(tok, hc, pos)
        loss2 = (out2["f_mix"].float() - target).square().mean()
        loss2.backward()
        for k_idx in range(len(m.mtp_round_ffns)):
            assert m.mtp_round_ffns[k_idx].gate_proj.weight.grad.abs().sum().item() > 0.0
            assert m.mtp_round_ffns[k_idx].up_proj.weight.grad.abs().sum().item() > 0.0
            assert m.mtp_round_ffns[k_idx].down_proj.weight.grad.abs().sum().item() > 0.0
        if m.mtp_round_ffn_norms is not None:
            for norm_mod in m.mtp_round_ffn_norms:
                assert norm_mod.weight.grad.abs().sum().item() > 0.0
        assert m.mtp_round_attn_lora.q_up.weight.grad.abs().sum().item() > 0.0
        assert m.mtp_round_attn_lora.o_up.weight.grad.abs().sum().item() > 0.0
        if mode != "dense_heavy_attn":
            assert m.mtp_round_attn_lora.q_down.weight.grad.abs().sum().item() > 0.0
            assert m.mtp_round_attn_lora.o_down.weight.grad.abs().sum().item() > 0.0
        assert m.mtp_halt_gate.proj.weight.grad.abs().sum().item() > 0.0
        gn2 = opt.step_with_clip(1.0)
        assert gn2 > 0.0

        if mode == "dense_heavy_attn":
            # Step 3: once q_up/o_up are non-zero, q_down/o_down also receive gradients
            opt.zero_grad(set_to_none=True)
            out3 = m.forward_one_draft_step(tok, hc, pos)
            loss3 = (out3["f_mix"].float() - target).square().mean()
            loss3.backward()
            assert m.mtp_round_attn_lora.q_down.weight.grad.abs().sum().item() > 0.0
            assert m.mtp_round_attn_lora.o_down.weight.grad.abs().sum().item() > 0.0
            assert opt.step_with_clip(1.0) > 0.0
    print("[PASS] test_gradient_flow_step1_and_step2_and_3tier_groups", flush=True)


def test_export_reload_and_mxfp4_quant_compat() -> None:
    torch.manual_seed(789)
    cfg = _mini_text_cfg()
    loop_cfg = TrainableMTPLoopConfig(
        steps=2,
        mode="dense_heavy_attn",
        gate_type="dynamic_sb",
        use_self_query=True,
        self_query_rank=32,
        round_ffn_size=128,
        round_ffn_layers=2,
        round_attn_lora_rank=16,
    )
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = pathlib.Path(tmp)
        orig_mtp_dir = tmp_p / "orig_mtp"
        ref_mxfp4_dir = tmp_p / "ref_mxfp4"
        target_dir = tmp_p / "target"
        q_out_dir = tmp_p / "quant_out"
        orig_mtp_dir.mkdir()
        ref_mxfp4_dir.mkdir()
        target_dir.mkdir()

        model = TrainableQwen4ExpMTP(cfg, loop_cfg, dtype=torch.bfloat16)
        with torch.no_grad():
            model.lm_head_weight.normal_(std=0.02)
            model.mtp_round_ffns[0].down_proj.weight.normal_(std=0.01)
            model.mtp_round_ffns[1].down_proj.weight.normal_(std=0.01)
            model.mtp_round_attn_lora.q_up.weight.normal_(std=0.01)
            model.mtp_round_attn_lora.o_up.weight.normal_(std=0.01)
            model.mtp_round_attn_lora.out_scale.normal_(std=0.1)

        (orig_mtp_dir / "config.json").write_text(json.dumps(cfg))
        (ref_mxfp4_dir / "config.json").write_text(json.dumps(cfg))
        (ref_mxfp4_dir / "hf_quant_config.json").write_text(
            json.dumps({"quantization": {"quant_algo": "W4A8_MXFP4_FP8"}})
        )
        # Save minimal orig mtp with indexer key + target model shards for from_pretrained
        save_file(
            {
                "mtp.layers.0.self_attn.indexer.wq_b.weight": torch.zeros(
                    4, cfg["hidden_size"], dtype=torch.bfloat16
                )
            },
            str(orig_mtp_dir / "model.safetensors"),
        )
        save_file(
            {
                "model.embed_tokens.weight": model.embed_tokens.weight.detach().clone(),
                "lm_head.weight": model.lm_head_weight.detach().clone(),
            },
            str(target_dir / "model-00001-of-00001.safetensors"),
        )
        (target_dir / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "weight_map": {
                        "model.embed_tokens.weight": "model-00001-of-00001.safetensors",
                        "lm_head.weight": "model-00001-of-00001.safetensors",
                    }
                }
            )
        )

        exported = model.export_mtp_state_dict(orig_mtp_dir, include_indexer=True)
        expected_phase4_keys = {
            "mtp.mtp_round_ffns.0.gate_proj.weight",
            "mtp.mtp_round_ffns.0.up_proj.weight",
            "mtp.mtp_round_ffns.0.down_proj.weight",
            "mtp.mtp_round_ffns.1.gate_proj.weight",
            "mtp.mtp_round_ffns.1.up_proj.weight",
            "mtp.mtp_round_ffns.1.down_proj.weight",
            "mtp.mtp_round_ffn_norms.0.weight",
            "mtp.mtp_round_attn_lora.q_down.weight",
            "mtp.mtp_round_attn_lora.q_up.weight",
            "mtp.mtp_round_attn_lora.o_down.weight",
            "mtp.mtp_round_attn_lora.o_up.weight",
            "mtp.mtp_round_attn_lora.out_scale",
            "mtp.layers.0.self_attn.indexer.wq_b.weight",
        }
        assert expected_phase4_keys.issubset(exported.keys())
        ckpt_path = tmp_p / "trained_bf16.safetensors"
        save_file(exported, str(ckpt_path))

        # Reload with from_pretrained using init_ckpt and check exact match
        reloaded = TrainableQwen4ExpMTP.from_pretrained(
            orig_mtp_dir, target_dir, loop_cfg, init_ckpt=ckpt_path
        )
        for name, p in reloaded.named_parameters():
            orig_p = dict(model.named_parameters())[name]
            assert torch.equal(p, orig_p), f"Reload mismatch on {name}"

        # Quantize via quantize_mtp_mxfp4 and verify routed experts are MXFP4 uint8 while Phase 4 stays BF16
        report = convert_bf16_mtp_to_mxfp4(
            bf16_ckpt=ckpt_path,
            out_dir=q_out_dir,
            ref_mxfp4_dir=ref_mxfp4_dir,
            keep_orig_experts=False,
            verify=True,
            device="cpu",
        )
        assert report["num_quantized_experts_proj"] == cfg["num_experts"] * 3
        with safe_open(str(q_out_dir / "model.safetensors"), framework="pt", device="cpu") as f:
            for k in expected_phase4_keys:
                t = f.get_tensor(k)
                assert t.dtype == torch.bfloat16, f"Expected BF16 for {k}, got {t.dtype}"
            assert f.get_tensor("mtp.layers.0.mlp.experts.0.gate_proj.weight").dtype == torch.uint8
            assert f.get_tensor("mtp.layers.0.mlp.experts.0.gate_proj.weight_scale").dtype == torch.uint8
    print("[PASS] test_export_reload_and_mxfp4_quant_compat", flush=True)


class _ToyMixedModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(999)
        self.layers = torch.nn.Linear(32, 16, bias=False, dtype=torch.bfloat16)
        self.norm_w = torch.nn.Parameter(torch.ones(16, dtype=torch.bfloat16))
        self.experts_0 = torch.nn.Linear(16, 16, bias=False, dtype=torch.bfloat16)
        self.experts_1 = torch.nn.Linear(16, 16, bias=False, dtype=torch.bfloat16)
        self.mtp_halt_gate = torch.nn.Parameter(torch.full((16,), 0.25, dtype=torch.bfloat16))
        self.mtp_round_ffn = torch.nn.Linear(16, 16, bias=False, dtype=torch.bfloat16)
        self.fp32_scalar = torch.nn.Parameter(torch.tensor([1.0, -2.0], dtype=torch.float32))


def _zero1_worker(
    rank: int,
    world_size: int,
    port: int,
    steps_grads: list[dict[str, torch.Tensor]],
    out_q: mp.Queue,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    m = _ToyMixedModel()
    named = list(m.named_parameters())
    tier_specs = [
        ("base", [named[0], named[1], named[6]], 1e-2, 0.05),
        ("experts", [named[2], named[3]], 5e-3, 0.05),
        ("new", [named[4], named[5]], 2e-2, 0.05),
    ]
    opt = _ShardedFP32MasterAdamW(
        tier_specs,
        rank=rank,
        world_size=world_size,
        device=torch.device("cpu"),
        betas=(0.9, 0.95),
        sharded=True,
    )
    norms = []
    for g_map in steps_grads:
        opt.zero_grad(set_to_none=True)
        for pname, p in m.named_parameters():
            if pname in g_map:
                p.grad = torch.tensor(g_map[pname], dtype=p.dtype, device=p.device)
        norms.append(opt.step_with_clip(0.5))
    dist.barrier()
    state = {k: v.detach().float().tolist() for k, v in m.state_dict().items()}
    out_q.put((rank, norms, state))
    dist.destroy_process_group()


def test_zero1_sharded_optimizer_parity_and_balance() -> None:
    # 1) 8-rank bin-packing balance check on realistic parameter shapes
    cfg = _mini_text_cfg()
    cfg["num_experts"] = 64
    loop_cfg = TrainableMTPLoopConfig(
        steps=2,
        mode="dual_full",
        gate_type="dynamic_sb",
        use_self_query=True,
        self_query_rank=32,
        round_ffn_size=128,
        round_ffn_layers=1,
        round_attn_lora_rank=16,
    )
    m_big = TrainableQwen4ExpMTP(cfg, loop_cfg, dtype=torch.bfloat16)
    new_n, base_n, exp_n, _ = m_big.trainable_parameter_groups_3tier()
    opt_sim = _ShardedFP32MasterAdamW(
        [("base", base_n, 2e-5, 0.01), ("experts", exp_n, 1e-5, 0.01), ("new", new_n, 3e-4, 0.01)],
        rank=0,
        world_size=8,
        device=torch.device("cpu"),
        sharded=True,
    )
    min_l, max_l = min(opt_sim.rank_loads), max(opt_sim.rank_loads)
    skew = float(max_l - min_l) / float(max(min_l, 1))
    assert skew < 0.05, f"Unbalanced 8-rank ZeRO-1 sharding: loads={opt_sim.rank_loads}"

    # 2) Exact numerical parity: 2-rank gloo sharded vs 1-rank unsharded over 3 steps
    ref_m = _ToyMixedModel()
    ref_named = list(ref_m.named_parameters())
    ref_opt = _ShardedFP32MasterAdamW(
        [
            ("base", [ref_named[0], ref_named[1], ref_named[6]], 1e-2, 0.05),
            ("experts", [ref_named[2], ref_named[3]], 5e-3, 0.05),
            ("new", [ref_named[4], ref_named[5]], 2e-2, 0.05),
        ],
        rank=0,
        world_size=1,
        device=torch.device("cpu"),
        sharded=False,
    )
    torch.manual_seed(2026)
    steps_grads: list[dict[str, list]] = []
    for s in range(3):
        g_map = {}
        for pname, p in ref_m.named_parameters():
            # Leave experts_1 with None grad on step 1 to verify sparse None-grad safety
            if s == 1 and "experts_1" in pname:
                continue
            g_map[pname] = (torch.randn_like(p) * 0.8).tolist()
        steps_grads.append(g_map)

    ref_norms = []
    for g_map in steps_grads:
        ref_opt.zero_grad(set_to_none=True)
        for pname, p in ref_m.named_parameters():
            if pname in g_map:
                p.grad = torch.tensor(g_map[pname], dtype=p.dtype, device=p.device)
        ref_norms.append(ref_opt.step_with_clip(0.5))

    # Check weight decay rules on ref_opt parameter groups
    for grp in ref_opt.optimizer.param_groups:
        wd = grp["weight_decay"]
        for mp_param in grp["params"]:
            if mp_param.ndim < 2:
                assert wd == 0.0, f"1D parameter should have weight_decay=0, got {wd}"

    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    port = 29631 + (os.getpid() % 100)
    procs = []
    for r in range(2):
        pr = ctx.Process(target=_zero1_worker, args=(r, 2, port, steps_grads, out_q))
        pr.start()
        procs.append(pr)
    results = [out_q.get(timeout=30) for _ in range(2)]
    for pr in procs:
        pr.join(timeout=30)
        assert pr.exitcode == 0, f"Worker failed with exitcode={pr.exitcode}"

    ref_sd = ref_m.state_dict()
    for rank_id, r_norms, r_sd in results:
        for step_i, (rn, gn) in enumerate(zip(ref_norms, r_norms)):
            assert abs(rn - gn) < 1e-5, f"rank={rank_id} step={step_i} grad_norm {rn} vs {gn}"
        for k, v_ref in ref_sd.items():
            diff = (torch.tensor(r_sd[k], dtype=torch.float32) - v_ref.float()).abs().max().item()
            assert diff <= 1e-6, f"rank={rank_id} param={k} max diff={diff}"
    print("[PASS] test_zero1_sharded_optimizer_parity_and_balance", flush=True)


def test_cli_args_and_max_train_shards() -> None:
    old_argv = sys.argv
    try:
        sys.argv = [
            "step2_train_looped_mtp_ddp.py",
            "--train-shards",
            "/tmp/s",
            "--out-dir",
            "/tmp/o",
            "--loop-mode",
            "dual_full",
            "--round-ffn-size",
            "4096",
            "--round-ffn-layers",
            "1",
            "--round-attn-lora-rank",
            "128",
            "--lr-experts",
            "1e-5",
            "--warmup-steps-experts",
            "15",
            "--zero-stage",
            "1",
            "--max-train-shards",
            "25",
            "--r0-anchor-weight",
            "0.35",
            "--halt-gate-warmup-steps",
            "60",
        ]
        args = parse_args()
        assert args.loop_mode == "dual_full"
        assert args.round_ffn_size == 4096
        assert args.round_ffn_layers == 1
        assert args.round_attn_lora_rank == 128
        assert args.lr_experts == 1e-5
        assert args.warmup_steps_experts == 15
        assert args.zero_stage == 1
        assert args.max_train_shards == 25
        assert args.r0_anchor_weight == 0.35
        assert args.halt_gate_warmup_steps == 60
    finally:
        sys.argv = old_argv

    with tempfile.TemporaryDirectory() as tmp:
        d = pathlib.Path(tmp)
        for i in range(5):
            torch.save({"samples": [{"hc_hidden_states": torch.zeros(1), "id": i}]}, str(d / f"shard_r0_{i:05d}.pt"))
        got = _load_shards(d, rank=0, world_size=1, max_shards=3)
        assert [x["id"] for x in got] == [0, 1, 2], f"Unexpected ids: {got}"
    print("[PASS] test_cli_args_and_max_train_shards", flush=True)


def _naive_moe_forward(moe: TrainableQwen4ExpMoE, x: torch.Tensor) -> torch.Tensor:
    orig_shape = x.shape
    x2d = x.reshape(-1, moe.hidden_size)
    shared = moe.forward_shared(x2d).float()
    probs = F.softmax(moe.gate(x2d).float(), dim=-1)
    tw, ti = torch.topk(probs, moe.top_k, dim=-1)
    if moe.norm_topk_prob:
        tw = tw / tw.sum(dim=-1, keepdim=True).clamp_min(1e-9)
    routed = torch.zeros_like(shared)
    for m_i in range(x2d.shape[0]):
        for k_i in range(moe.top_k):
            eid = int(ti[m_i, k_i].item())
            routed[m_i] += tw[m_i, k_i] * moe.experts[eid](x2d[m_i : m_i + 1]).float()[0]
    return (shared + routed).to(x.dtype).view(orig_shape)


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().cpu().float().reshape(-1)
    bf = b.detach().cpu().float().reshape(-1)
    return F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item()


def test_moe_musa_vs_cpu_and_r0kv() -> None:
    # 1) Verify gather/inv_order MoE parity (forward + backward) on musa:0 vs cpu (or vs naive loop)
    torch.manual_seed(2027)
    moe_cpu = TrainableQwen4ExpMoE(
        hidden_size=128,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_experts=16,
        top_k=3,
        norm_topk_prob=True,
        dtype=torch.bfloat16,
    )
    x_base = (torch.randn(2, 12, 128, dtype=torch.bfloat16) * 0.5).detach()
    g_out = torch.randn_like(x_base)

    # Naive loop reference on CPU
    with torch.no_grad():
        ref_naive = _naive_moe_forward(moe_cpu, x_base)
        ref_fast = moe_cpu(x_base)
    assert _cos(ref_fast, ref_naive) >= 0.9999

    x_c = x_base.clone().requires_grad_(True)
    y_c = moe_cpu(x_c)
    (y_c.float() * g_out.float()).sum().backward()

    has_musa = hasattr(torch, "musa") and torch.musa.is_available()
    if has_musa:
        dev = torch.device("musa:0")
        moe_m = TrainableQwen4ExpMoE(
            hidden_size=128,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
            num_experts=16,
            top_k=3,
            norm_topk_prob=True,
            dtype=torch.bfloat16,
        ).to(dev)
        with torch.no_grad():
            for (_, pm), (_, pc) in zip(moe_m.named_parameters(), moe_cpu.named_parameters()):
                pm.copy_(pc)
        x_m = x_base.to(dev).clone().requires_grad_(True)
        y_m = moe_m(x_m)
        (y_m.float() * g_out.to(dev).float()).sum().backward()
        assert _cos(y_m, y_c) >= 0.999, f"MUSA vs CPU MoE fwd cos={_cos(y_m, y_c)}"
        assert _cos(x_m.grad, x_c.grad) >= 0.999, f"MUSA vs CPU MoE d_x cos={_cos(x_m.grad, x_c.grad)}"
        assert _cos(moe_m.gate.weight.grad, moe_cpu.gate.weight.grad) >= 0.999
        exp_checked = 0
        for (_, pm), (_, pc) in zip(moe_m.experts.named_parameters(), moe_cpu.experts.named_parameters()):
            if pc.grad is not None and pc.grad.abs().sum().item() > 0:
                assert pm.grad is not None
                c_val = _cos(pm.grad, pc.grad)
                assert c_val >= 0.999, f"MUSA vs CPU expert grad cos={c_val}"
                exp_checked += 1
        assert exp_checked > 0

    # 2) Verify forward_one_draft_step reuses Round-0 (K_0, V_0) in Round 1 (override_cur_kv)
    #    at both k=1 (past_kv_step1=None) and k=2 (past_kv_step1 != None), with full gradient flow.
    cfg = _mini_text_cfg()
    loop_cfg = TrainableMTPLoopConfig(
        steps=2,
        mode="dual_full",
        gate_type="dynamic_sb",
        use_self_query=True,
        self_query_rank=32,
        round_ffn_size=128,
        round_ffn_layers=1,
        round_attn_lora_rank=16,
    )
    run_dev = torch.device("musa:0") if has_musa else torch.device("cpu")
    m = TrainableQwen4ExpMTP(cfg, loop_cfg, dtype=torch.bfloat16).to(run_dev).train()
    with torch.no_grad():
        m.lm_head_weight.normal_(std=0.02)
        m.mtp_round_ffns[0].down_proj.weight.normal_(std=0.01)
        m.mtp_round_attn_lora.q_up.weight.normal_(std=0.01)
        m.mtp_round_attn_lora.o_up.weight.normal_(std=0.01)
    B, T = 1, 8
    tok = torch.randint(0, cfg["vocab_size"], (B, T), device=run_dev)
    hc = (torch.randn(B, T, cfg["hc_count"] * cfg["hidden_size"], device=run_dev, dtype=torch.bfloat16) * 0.2)
    pos = torch.arange(T, dtype=torch.long, device=run_dev).unsqueeze(0)

    seen_overrides: list = []
    orig_attn_fwd = m.layers[0].self_attn.forward

    def spy_attn(*args, **kwargs):
        seen_overrides.append(kwargs.get("override_cur_kv"))
        return orig_attn_fwd(*args, **kwargs)

    m.layers[0].self_attn.forward = spy_attn
    try:
        out_k1 = m.forward_one_draft_step(tok, hc, pos)
        out_k2 = m.forward_one_draft_step(
            tok, out_k1["hc_out"], pos + 1, past_kv_step1=out_k1["cur_kv"]
        )
    finally:
        m.layers[0].self_attn.forward = orig_attn_fwd

    assert len(seen_overrides) == 4
    assert seen_overrides[0] is None and seen_overrides[1] is out_k1["cur_kv"]
    assert seen_overrides[2] is None and seen_overrides[3] is out_k2["cur_kv"]

    # 3) Verify _chunked_fused_step_kl returns accurate kl_r0_sum with & without checkpointing
    top_ids = torch.randint(0, cfg["vocab_size"], (T, 4), device=run_dev)
    top_lps = torch.log_softmax(torch.randn(T, 4, device=run_dev), dim=-1)
    q_w = out_k2["q_weights"][0]
    f_rounds = [fr[0] for fr in out_k2["f_rounds"]]
    f_mix = out_k2["f_mix"][0]

    r_no_ckpt = _chunked_fused_step_kl(
        f_rounds, f_mix, q_w, m.lm_head_weight, top_ids, top_lps,
        mix_mode="hidden", target_r_count=2, chunk_tokens=4,
        use_checkpoint=False, collect_diagnostics=True,
    )
    r_ckpt = _chunked_fused_step_kl(
        f_rounds, f_mix, q_w, m.lm_head_weight, top_ids, top_lps,
        mix_mode="hidden", target_r_count=2, chunk_tokens=4,
        use_checkpoint=True, collect_diagnostics=False,
    )
    assert abs(r_no_ckpt["kl_r0_sum"].item() - r_ckpt["kl_r0_sum"].item()) < 1e-4
    loss = (r_ckpt["kl_mix_sum"] + 0.35 * r_ckpt["kl_r0_sum"]) / float(T)
    loss.backward()
    assert m.mtp_round_attn_lora.q_down.weight.grad.abs().sum().item() > 0.0
    assert m.layers[0].self_attn.q_proj.weight.grad.abs().sum().item() > 0.0
    print(f"[PASS] test_moe_musa_vs_cpu_and_r0kv (has_musa={has_musa})", flush=True)


def main() -> int:
    test_zero_init_identity()
    test_gradient_flow_step1_and_step2_and_3tier_groups()
    test_export_reload_and_mxfp4_quant_compat()
    test_zero1_sharded_optimizer_parity_and_balance()
    test_cli_args_and_max_train_shards()
    test_moe_musa_vs_cpu_and_r0kv()
    print("PHASE4_TRAIN_UNIT_PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
