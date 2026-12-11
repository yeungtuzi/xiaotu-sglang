#!/usr/bin/env python3
"""Stage 2: Multi-GPU / 8-GPU torch_musa DDP distillation for Looped MTP.

Trains ONLY the 1-layer BF16 NextN module + Self-Query Q + Stick-Breaking Halt Gate
while freezing target backbone, shared embed_tokens, and lm_head. Supports `mccl`
backend on MTT S5000, differential LRs, cosine schedule with separate warmup,
multi-depth weighted forward-KL loss, global-batch anti-collapse gate entropy
regularization, and validation simulated-gamma tracking.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import re
import time
from typing import Any, Optional

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from safetensors.torch import save_file

from model_trainable_mtp import TrainableMTPLoopConfig, TrainableQwen4ExpMTP


def _parse_source_weights(spec: Optional[str]) -> dict[str, float]:
    """Parse --source-weights from JSON dict or comma-separated 'key=weight' string."""
    if not spec or not str(spec).strip():
        return {}
    s = str(spec).strip()
    out: dict[str, float] = {}
    if s.startswith("{"):
        raw = json.loads(s)
        if not isinstance(raw, dict):
            raise ValueError(f"--source-weights JSON must be an object, got {type(raw)}")
        for k, v in raw.items():
            fv = float(v)
            if fv <= 0.0:
                raise ValueError(f"Non-positive weight for {k!r}: {fv}")
            out[str(k)] = fv
        return out
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"Invalid --source-weights entry {part!r}; expected key=val")
        k, v = part.split("=", 1)
        fv = float(v.strip())
        if fv <= 0.0:
            raise ValueError(f"Non-positive weight for {k.strip()!r}: {fv}")
        out[k.strip()] = fv
    return out


def _build_sample_weights(
    samples: list[dict[str, Any]], source_weights: dict[str, float]
) -> Optional[list[float]]:
    if not source_weights:
        return None
    weights: list[float] = []
    for item in samples:
        src = str(item.get("source", "unknown"))
        cat = str(item.get("category", "unknown"))
        if src in source_weights:
            weights.append(source_weights[src])
        elif cat in source_weights:
            weights.append(source_weights[cat])
        else:
            weights.append(1.0)
    return weights


def _init_musa_if_needed() -> None:
    try:
        import torch_musa  # noqa: F401
    except Exception:
        pass


def _select_device_and_backend(local_rank: int) -> tuple[torch.device, str]:
    _init_musa_if_needed()
    has_musa = hasattr(torch, "musa") and torch.musa.is_available()
    if has_musa:
        torch.musa.set_device(local_rank)
        dev = torch.device(f"musa:{local_rank}")
        backend = "mccl" if getattr(dist, "is_mccl_available", lambda: False)() else "gloo"
    elif torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        dev = torch.device(f"cuda:{local_rank}")
        backend = "nccl"
    else:
        dev = torch.device("cpu")
        backend = "gloo"
    return dev, backend


def _synchronize_device(dev: torch.device) -> None:
    if dev.type == "musa" and hasattr(torch, "musa"):
        torch.musa.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


def _max_mem_gb(dev: torch.device) -> float:
    if dev.type == "musa" and hasattr(torch, "musa"):
        return torch.musa.max_memory_allocated() / (1024**3)
    if dev.type == "cuda":
        return torch.cuda.max_memory_allocated() / (1024**3)
    return 0.0


def _cosine_lr_multiplier(step: int, warmup_steps: int, total_steps: int) -> float:
    if total_steps <= 1:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return max(0.05, float(step + 1) / float(warmup_steps))
    progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    progress = min(max(progress, 0.0), 1.0)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))


def _shard_sort_key(sp: pathlib.Path) -> tuple[int, str]:
    m = re.search(r"(\d+)\.pt$", sp.name)
    return (int(m.group(1)) if m else 0, sp.name)


def _load_shards(
    shards_dirs: pathlib.Path | list[pathlib.Path],
    shard_range: Optional[tuple[int, int]] = None,
    *,
    rank: int = 0,
    world_size: int = 1,
    max_shards: int = 0,
) -> list[dict[str, Any]]:
    dir_list = [shards_dirs] if isinstance(shards_dirs, pathlib.Path) else list(shards_dirs)
    shard_files: list[pathlib.Path] = []
    for d in dir_list:
        manifest_p = d / "manifest.json"
        if manifest_p.exists():
            manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
            shard_files.extend(pathlib.Path(p) for p in manifest["shards"])
        else:
            shard_files.extend(sorted(d.glob("shard_*.pt"), key=_shard_sort_key))
    if shard_range is not None:
        s0, s1 = shard_range
        shard_files = shard_files[s0:s1]
    if max_shards > 0:
        shard_files = shard_files[:max_shards]

    samples: list[dict[str, Any]] = []
    if world_size > 1 and len(shard_files) >= world_size:
        my_shards = [sp for sp_idx, sp in enumerate(shard_files) if (sp_idx % world_size) == rank]
        for sp in my_shards:
            payload = torch.load(str(sp), map_location="cpu")
            for item in payload["samples"]:
                if "hc_hidden_states" not in item:
                    continue
                samples.append(item)
        return samples

    global_idx = 0
    for sp in shard_files:
        payload = torch.load(str(sp), map_location="cpu")
        for item in payload["samples"]:
            if "hc_hidden_states" not in item:
                continue
            if world_size <= 1 or (global_idx % world_size) == rank:
                samples.append(item)
            global_idx += 1
    return samples


def _chunked_topm_kl_from_features(
    features: torch.Tensor,
    lm_head_weight: torch.Tensor,
    top_ids: torch.Tensor,
    top_logprobs: torch.Tensor,
    chunk_tokens: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute mean forward KL(P_teacher || pi_student) and top-1 agreement in chunks.

    features: [N, H], top_ids: [N, M], top_logprobs: [N, M].
    Returns (scalar_kl_sum, top1_correct_count) without materializing full [N, V] FP32.
    """
    N = features.shape[0]
    kl_sum = features.new_zeros((), dtype=torch.float32)
    top1_hits = 0
    for s in range(0, N, chunk_tokens):
        e = min(s + chunk_tokens, N)
        f_ch = features[s:e]
        tid_ch = top_ids[s:e]
        tlp_ch = top_logprobs[s:e].float()

        logits = F.linear(f_ch.to(lm_head_weight.dtype), lm_head_weight).float()  # [C, V]
        logp = F.log_softmax(logits, dim=-1)
        pred_top1 = logits.argmax(dim=-1)
        top1_hits += int((pred_top1 == tid_ch[:, 0]).sum().item())

        p_teach = torch.exp(tlp_ch)
        p_teach = p_teach / p_teach.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        log_p_teach = torch.log(p_teach.clamp_min(1e-9))

        stud_lp = logp.gather(-1, tid_ch.clamp_min(0))
        kl_tok = (p_teach * (log_p_teach - stud_lp)).sum(dim=-1)
        kl_sum = kl_sum + kl_tok.sum()
    return kl_sum, torch.tensor(top1_hits, device=features.device, dtype=torch.float32)


def _chunked_probs_mix_kl(
    f_rounds: list[torch.Tensor],
    q_weights: torch.Tensor,
    lm_head_weight: torch.Tensor,
    top_ids: torch.Tensor,
    top_logprobs: torch.Tensor,
    chunk_tokens: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Forward KL and top-1 hit count for probability-space mixture sum_r q(r) * pi_r."""
    N = f_rounds[0].shape[0]
    R = len(f_rounds)
    kl_sum = f_rounds[0].new_zeros((), dtype=torch.float32)
    top1_hits = 0
    for s in range(0, N, chunk_tokens):
        e = min(s + chunk_tokens, N)
        tid_ch = top_ids[s:e]
        tlp_ch = top_logprobs[s:e].float()
        q_ch = q_weights[s:e].float()  # [C, R]

        log_terms = []
        for r in range(R):
            logits_r = F.linear(
                f_rounds[r][s:e].to(lm_head_weight.dtype), lm_head_weight
            ).float()
            lp_r = F.log_softmax(logits_r, dim=-1)
            log_terms.append(torch.log(q_ch[:, r : r + 1].clamp_min(1e-7)) + lp_r)
        logp_mix = torch.logsumexp(torch.stack(log_terms, dim=0), dim=0)
        pred_top1 = logp_mix.argmax(dim=-1)
        top1_hits += int((pred_top1 == tid_ch[:, 0]).sum().item())

        p_teach = torch.exp(tlp_ch)
        p_teach = p_teach / p_teach.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        log_p_teach = torch.log(p_teach.clamp_min(1e-9))
        stud_lp = logp_mix.gather(-1, tid_ch.clamp_min(0))
        kl_sum = kl_sum + (p_teach * (log_p_teach - stud_lp)).sum(dim=-1).sum()
    return kl_sum, torch.tensor(top1_hits, device=f_rounds[0].device, dtype=torch.float32)


def _chunked_logits_mix_kl(
    f_rounds: list[torch.Tensor],
    q_weights: torch.Tensor,
    lm_head_weight: torch.Tensor,
    top_ids: torch.Tensor,
    top_logprobs: torch.Tensor,
    chunk_tokens: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Forward KL and top-1 hit count for logit-space mixture sum_r q(r) * z_r."""
    N = f_rounds[0].shape[0]
    R = len(f_rounds)
    kl_sum = f_rounds[0].new_zeros((), dtype=torch.float32)
    top1_hits = 0
    for s in range(0, N, chunk_tokens):
        e = min(s + chunk_tokens, N)
        tid_ch = top_ids[s:e]
        tlp_ch = top_logprobs[s:e].float()
        q_ch = q_weights[s:e].float()

        logits_mix = 0.0
        for r in range(R):
            logits_r = F.linear(
                f_rounds[r][s:e].to(lm_head_weight.dtype), lm_head_weight
            ).float()
            logits_mix = logits_mix + q_ch[:, r : r + 1] * logits_r
        logp_mix = F.log_softmax(logits_mix, dim=-1)
        pred_top1 = logp_mix.argmax(dim=-1)
        top1_hits += int((pred_top1 == tid_ch[:, 0]).sum().item())

        p_teach = torch.exp(tlp_ch)
        p_teach = p_teach / p_teach.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        log_p_teach = torch.log(p_teach.clamp_min(1e-9))
        stud_lp = logp_mix.gather(-1, tid_ch.clamp_min(0))
        kl_sum = kl_sum + (p_teach * (log_p_teach - stud_lp)).sum(dim=-1).sum()
    return kl_sum, torch.tensor(top1_hits, device=f_rounds[0].device, dtype=torch.float32)


def _chunked_fused_step_kl(
    f_rounds: list[torch.Tensor],
    f_mix: torch.Tensor,
    q_k: torch.Tensor,
    lm_head_weight: torch.Tensor,
    top_ids: torch.Tensor,
    top_logprobs: torch.Tensor,
    *,
    mix_mode: str,
    target_r_count: int = 1,
    chunk_tokens: int = 128,
    use_checkpoint: bool = False,
    collect_diagnostics: bool = True,
) -> dict[str, Any]:
    """Single-pass chunked KL(P_teacher || pi_r / pi_mix) plus per-round & rescue diagnostics.

    Runs only ONE lm_head matmul per round r per chunk (cutting probs/logits LM-head work in half)
    and optionally activation-checkpoints each chunk to bound [C, vocab_size] FP32 memory across K steps.
    """
    N = f_mix.shape[0]
    n_rounds = len(f_rounds)
    dev = f_mix.device
    has_sb_multi = target_r_count > 1 and n_rounds == target_r_count

    kl_rounds_sum = f_mix.new_zeros((), dtype=torch.float32)
    kl_mix_sum = f_mix.new_zeros((), dtype=torch.float32)
    kl_reconsider_sum = f_mix.new_zeros((), dtype=torch.float32)
    kl_r0_sum = f_mix.new_zeros((), dtype=torch.float32)

    round_hits = [0.0] * target_r_count
    mix_hits = 0.0
    mix_top2_hits = 0.0
    rescued = 0.0
    broken = 0.0
    q_rec_wrong_sum = 0.0
    r0_wrong_cnt = 0.0
    q_rec_right_sum = 0.0
    r0_right_cnt = 0.0

    def _chunk_kl_core(
        p_teach: torch.Tensor,
        log_p_teach: torch.Tensor,
        tid_ch: torch.Tensor,
        q_ch: torch.Tensor,
        f_mix_ch: torch.Tensor,
        *f_r_ch_list: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        kl_r_ch = f_mix_ch.new_zeros((), dtype=torch.float32)
        kl_rec_ch = f_mix_ch.new_zeros((), dtype=torch.float32)
        kl_r0_ch = f_mix_ch.new_zeros((), dtype=torch.float32)
        logits_cache: list[torch.Tensor] = []
        lp_cache: list[torch.Tensor] = []
        for r_idx, f_r_ch in enumerate(f_r_ch_list):
            logits_r = F.linear(f_r_ch.to(lm_head_weight.dtype), lm_head_weight).float()
            lp_r = F.log_softmax(logits_r, dim=-1)
            stud_lp_r = lp_r.gather(-1, tid_ch)
            kl_tok_r = (p_teach * (log_p_teach - stud_lp_r)).sum(dim=-1)
            if has_sb_multi:
                kl_r_ch = kl_r_ch + (q_ch[:, r_idx] * kl_tok_r).sum()
                if r_idx == 0:
                    kl_r0_ch = kl_r0_ch + kl_tok_r.sum()
                else:
                    kl_rec_ch = kl_rec_ch + kl_tok_r.sum()
            else:
                kl_r_ch = kl_r_ch + kl_tok_r.sum()
                if r_idx == 0:
                    kl_r0_ch = kl_r0_ch + kl_tok_r.sum()
            if has_sb_multi and mix_mode == "logits":
                logits_cache.append(logits_r)
            elif has_sb_multi and mix_mode == "probs":
                lp_cache.append(lp_r)
            elif n_rounds == 1:
                lp_cache.append(lp_r)

        if has_sb_multi and n_rounds > 1:
            kl_rec_ch = kl_rec_ch / float(n_rounds - 1)

        if has_sb_multi and mix_mode == "probs":
            log_terms = [
                torch.log(q_ch[:, r_i : r_i + 1].clamp_min(1e-7)) + lp_cache[r_i]
                for r_i in range(n_rounds)
            ]
            lp_mix = torch.logsumexp(torch.stack(log_terms, dim=0), dim=0)
        elif has_sb_multi and mix_mode == "logits":
            logits_mix = q_ch[:, 0:1] * logits_cache[0]
            for r_i in range(1, n_rounds):
                logits_mix = logits_mix + q_ch[:, r_i : r_i + 1] * logits_cache[r_i]
            lp_mix = F.log_softmax(logits_mix, dim=-1)
        elif n_rounds > 1 or not lp_cache:
            logits_mix = F.linear(
                f_mix_ch.to(lm_head_weight.dtype), lm_head_weight
            ).float()
            lp_mix = F.log_softmax(logits_mix, dim=-1)
        else:
            lp_mix = lp_cache[0]

        stud_lp_mix = lp_mix.gather(-1, tid_ch)
        kl_mix_ch = (p_teach * (log_p_teach - stud_lp_mix)).sum(dim=-1).sum()
        return kl_r_ch, kl_mix_ch, kl_rec_ch, kl_r0_ch

    for s in range(0, N, chunk_tokens):
        e = min(s + chunk_tokens, N)
        tid_ch = top_ids[s:e].clamp_min(0)
        tlp_ch = top_logprobs[s:e].float()
        q_ch = q_k[s:e].float()
        f_mix_ch = f_mix[s:e]
        f_r_ch_list = [fr[s:e] for fr in f_rounds]

        p_teach = torch.exp(tlp_ch)
        p_teach = p_teach / p_teach.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        log_p_teach = torch.log(p_teach.clamp_min(1e-9))

        if use_checkpoint and torch.is_grad_enabled():
            kl_r_ch, kl_mix_ch, kl_rec_ch, kl_r0_ch = torch.utils.checkpoint.checkpoint(
                _chunk_kl_core,
                p_teach,
                log_p_teach,
                tid_ch,
                q_ch,
                f_mix_ch,
                *f_r_ch_list,
                use_reentrant=False,
            )
            kl_rounds_sum = kl_rounds_sum + kl_r_ch
            kl_mix_sum = kl_mix_sum + kl_mix_ch
            kl_reconsider_sum = kl_reconsider_sum + kl_rec_ch
            kl_r0_sum = kl_r0_sum + kl_r0_ch
            continue

        if collect_diagnostics:
            with torch.no_grad():
                gt = tid_ch[:, 0]
                preds_per_round: list[torch.Tensor] = []
                lp_diag: list[torch.Tensor] = []
                logits_diag: list[torch.Tensor] = []
                for r_idx, f_r_ch in enumerate(f_r_ch_list):
                    logits_r = F.linear(
                        f_r_ch.to(lm_head_weight.dtype), lm_head_weight
                    ).float()
                    pred_r = logits_r.argmax(dim=-1)
                    preds_per_round.append(pred_r)
                    hit_r = float((pred_r == gt).sum().item())
                    round_hits[r_idx] += hit_r
                    if n_rounds == 1 and target_r_count > 1:
                        for pad_i in range(1, target_r_count):
                            round_hits[pad_i] += hit_r
                    if has_sb_multi and mix_mode == "logits":
                        logits_diag.append(logits_r)
                    elif has_sb_multi and mix_mode == "probs":
                        lp_diag.append(F.log_softmax(logits_r, dim=-1))
                    elif n_rounds == 1:
                        logits_diag.append(logits_r)

                if has_sb_multi and mix_mode == "probs":
                    log_terms = [
                        torch.log(q_ch[:, r_i : r_i + 1].clamp_min(1e-7)) + lp_diag[r_i]
                        for r_i in range(n_rounds)
                    ]
                    mix_scores = torch.logsumexp(torch.stack(log_terms, dim=0), dim=0)
                elif has_sb_multi and mix_mode == "logits":
                    mix_scores = q_ch[:, 0:1] * logits_diag[0]
                    for r_i in range(1, n_rounds):
                        mix_scores = mix_scores + q_ch[:, r_i : r_i + 1] * logits_diag[r_i]
                elif n_rounds > 1 or not logits_diag:
                    mix_scores = F.linear(
                        f_mix_ch.to(lm_head_weight.dtype), lm_head_weight
                    ).float()
                else:
                    mix_scores = logits_diag[0]

                pred_mix = mix_scores.argmax(dim=-1)
                mix_hits += float((pred_mix == gt).sum().item())
                k_top2 = min(2, mix_scores.shape[-1])
                top2_idx = mix_scores.topk(k_top2, dim=-1).indices
                mix_top2_hits += float((top2_idx == gt.unsqueeze(-1)).any(dim=-1).sum().item())

                r0_ok = preds_per_round[0] == gt
                mix_ok = pred_mix == gt
                rescued += float((~r0_ok & mix_ok).sum().item())
                broken += float((r0_ok & ~mix_ok).sum().item())
                if target_r_count > 1:
                    q_rec = 1.0 - q_ch[:, 0]
                    q_rec_wrong_sum += float(q_rec[~r0_ok].sum().item())
                    r0_wrong_cnt += float((~r0_ok).sum().item())
                    q_rec_right_sum += float(q_rec[r0_ok].sum().item())
                    r0_right_cnt += float(r0_ok.sum().item())

        kl_r_ch, kl_mix_ch, kl_rec_ch, kl_r0_ch = _chunk_kl_core(
            p_teach, log_p_teach, tid_ch, q_ch, f_mix_ch, *f_r_ch_list
        )
        kl_rounds_sum = kl_rounds_sum + kl_r_ch
        kl_mix_sum = kl_mix_sum + kl_mix_ch
        kl_reconsider_sum = kl_reconsider_sum + kl_rec_ch
        kl_r0_sum = kl_r0_sum + kl_r0_ch

    return {
        "kl_rounds_sum": kl_rounds_sum,
        "kl_mix_sum": kl_mix_sum,
        "kl_reconsider_sum": kl_reconsider_sum,
        "kl_r0_sum": kl_r0_sum,
        "round_hits": round_hits,
        "mix_hits": mix_hits,
        "mix_top2_hits": mix_top2_hits,
        "rescued": rescued,
        "broken": broken,
        "q_rec_wrong_sum": q_rec_wrong_sum,
        "r0_wrong_cnt": r0_wrong_cnt,
        "q_rec_right_sum": q_rec_right_sum,
        "r0_right_cnt": r0_right_cnt,
    }


def _compute_sample_loss_and_stats(
    model_module: TrainableQwen4ExpMTP,
    raw_model: TrainableQwen4ExpMTP,
    sample: dict[str, Any],
    dev: torch.device,
    *,
    num_draft_steps: int,
    step_weights: list[float],
    alpha: float,
    mix_mode: str,
    kl_chunk_tokens: int,
    rollout_mode: str = "teacher",
    kl_checkpoint: bool = False,
    aux_reconsider_weight: float = 0.0,
    r0_anchor_weight: float = 0.0,
    is_train: bool = True,
) -> dict[str, Any]:
    """Unroll K draft steps on one sequence and compute multi-depth distill KL + q stats."""
    lm_head_w = raw_model.lm_head_weight
    ids = sample["input_ids"].long().to(dev)
    hc = sample["hc_hidden_states"].to(lm_head_w.dtype).to(dev)
    t_ids = sample["teacher_top_ids"].long().to(dev)
    t_lps = sample["teacher_top_logprobs"].to(dev)
    prompt_len = int(sample["prompt_len"])
    L = int(ids.shape[0])
    if L < num_draft_steps + 3:
        raise ValueError(f"Sequence too short (L={L}) for K={num_draft_steps}")

    # Step k=1 input sequence length T1 = L - 1: token ids[1:] paired with target_hc[:-1]
    T1 = L - 1
    pos_base = torch.arange(0, T1, device=dev, dtype=torch.long).unsqueeze(0)
    sup_start = max(0, prompt_len - 2)  # index t predicts ids[t+2] / teacher_top[t+1]

    R = raw_model.loop_cfg.steps

    hc_cur = hc[:-1].unsqueeze(0)  # [1, T1, 10240]
    past_kv_step1 = None
    chain_kv_list: list[tuple[torch.Tensor, torch.Tensor]] = []
    cur_token_ids = ids[1:].unsqueeze(0)  # [1, T1]

    distill_loss = torch.zeros((), dtype=torch.float32, device=dev)
    q_acc_list: list[torch.Tensor] = []
    per_k_stats: list[dict[str, float]] = []

    for k_idx in range(num_draft_steps):
        # k_idx=0 -> step k=1 predicting teacher index t+1 (pos t_out = t+1)
        out = raw_model.forward_one_draft_step(
            cur_token_ids,
            hc_cur,
            pos_base + k_idx,
            past_kv_step1=past_kv_step1,
            chain_kv_list=chain_kv_list if k_idx > 0 else None,
        )

        if k_idx == 0:
            past_kv_step1 = out["cur_kv"]
        else:
            chain_kv_list.append(out["cur_kv"])

        # Valid supervised targets exist while target_idx = t + k_idx + 1 < L
        end_t = L - 1 - k_idx
        if end_t <= sup_start:
            break
        n_sup = end_t - sup_start
        tgt_slice = slice(sup_start + 1 + k_idx, end_t + 1 + k_idx)
        sup_tid = t_ids[tgt_slice]  # [n_sup, M]
        sup_tlp = t_lps[tgt_slice]  # [n_sup, M]

        q_k = out["q_weights"][0, sup_start:end_t].float()  # [n_sup, R]
        f_rounds_sup = [fr[0, sup_start:end_t] for fr in out["f_rounds"]]
        f_mix_sup = out["f_mix"][0, sup_start:end_t]

        kl_res = _chunked_fused_step_kl(
            f_rounds_sup,
            f_mix_sup,
            q_k,
            lm_head_w,
            sup_tid,
            sup_tlp,
            mix_mode=mix_mode,
            target_r_count=R,
            chunk_tokens=kl_chunk_tokens,
            use_checkpoint=bool(kl_checkpoint and is_train),
            collect_diagnostics=not is_train,
        )
        kl_rounds_mean = kl_res["kl_rounds_sum"] / float(n_sup)
        kl_mix_mean = kl_res["kl_mix_sum"] / float(n_sup)

        wk = float(step_weights[k_idx] if k_idx < len(step_weights) else step_weights[-1])
        step_loss = kl_rounds_mean + float(alpha) * kl_mix_mean
        if is_train and aux_reconsider_weight > 0.0 and R > 1 and len(f_rounds_sup) == R:
            kl_rec_mean = kl_res["kl_reconsider_sum"] / float(n_sup)
            step_loss = step_loss + float(aux_reconsider_weight) * kl_rec_mean
        if is_train and r0_anchor_weight > 0.0 and R > 1 and len(f_rounds_sup) == R:
            kl_r0_mean = kl_res["kl_r0_sum"] / float(n_sup)
            step_loss = step_loss + float(r0_anchor_weight) * kl_r0_mean
        distill_loss = distill_loss + wk * step_loss
        if R > 1:
            q_acc_list.append(q_k)

        per_k_stats.append(
            {
                "k": k_idx + 1,
                "n_sup": float(n_sup),
                "kl_rounds": float(kl_rounds_mean.detach().item()),
                "kl_mix": float(kl_mix_mean.detach().item()),
                "r0_hits": kl_res["round_hits"][0],
                "round_hits": kl_res["round_hits"],
                "mix_hits": kl_res["mix_hits"],
                "mix_top2_hits": kl_res["mix_top2_hits"],
                "rescued": kl_res["rescued"],
                "broken": kl_res["broken"],
                "q_rec_wrong_sum": kl_res["q_rec_wrong_sum"],
                "r0_wrong_cnt": kl_res["r0_wrong_cnt"],
                "q_rec_right_sum": kl_res["q_rec_right_sum"],
                "r0_right_cnt": kl_res["r0_right_cnt"],
            }
        )

        # Prepare next draft step inputs if another step follows
        if k_idx + 1 < num_draft_steps:
            hc_cur = out["hc_out"]  # differentiable propagation across steps!
            if rollout_mode == "teacher":
                # Parallel multi-step teacher-forced token ids: step k+1 sees ground-truth x_{t+k+2}
                shift = k_idx + 2
                next_ids = torch.cat(
                    (
                        ids[shift:],
                        torch.full((shift - 1,), int(ids[-1].item()), device=dev, dtype=torch.long),
                    ),
                    dim=0,
                ).unsqueeze(0)
                cur_token_ids = next_ids
            else:
                # Student self-prediction rollout (exact inference mirror for validation sim_gamma)
                with torch.no_grad():
                    f_full = out["f_mix"][0]
                    pred_ids = torch.empty((T1,), dtype=torch.long, device=dev)
                    for s in range(0, T1, kl_chunk_tokens):
                        e = min(s + kl_chunk_tokens, T1)
                        if R > 1 and len(out["f_rounds"]) == R and mix_mode == "probs":
                            qw_ch = out["q_weights"][0, s:e].float()
                            lt = [
                                torch.log(qw_ch[:, r_i : r_i + 1].clamp_min(1e-7))
                                + F.log_softmax(
                                    F.linear(out["f_rounds"][r_i][0, s:e].to(lm_head_w.dtype), lm_head_w).float(),
                                    dim=-1,
                                )
                                for r_i in range(R)
                            ]
                            pred_ids[s:e] = torch.logsumexp(torch.stack(lt, dim=0), dim=0).argmax(dim=-1)
                        elif R > 1 and len(out["f_rounds"]) == R and mix_mode == "logits":
                            qw_ch = out["q_weights"][0, s:e].float()
                            zm = sum(
                                qw_ch[:, r_i : r_i + 1]
                                * F.linear(out["f_rounds"][r_i][0, s:e].to(lm_head_w.dtype), lm_head_w).float()
                                for r_i in range(R)
                            )
                            pred_ids[s:e] = zm.argmax(dim=-1)
                        else:
                            pred_ids[s:e] = F.linear(
                                f_full[s:e].to(lm_head_w.dtype), lm_head_w
                            ).argmax(dim=-1)
                    cur_token_ids = pred_ids.unsqueeze(0)

    q_all = torch.cat(q_acc_list, dim=0) if q_acc_list else None
    return {
        "distill_loss": distill_loss,
        "q_all": q_all,
        "per_k": per_k_stats,
    }


def _compute_global_entropy_reg(
    q_all: Optional[torch.Tensor],
    beta: float,
    world_size: int,
    dev: torch.device,
) -> tuple[torch.Tensor, list[float], float]:
    """Differentiable global-batch marginal gate entropy regularization.

    Maximizes H(q_bar) = -sum_r q_bar(r) log q_bar(r) by minimizing L_reg = -beta * H(q_bar).
    """
    if q_all is None or beta <= 0.0 or q_all.shape[-1] <= 1:
        return torch.zeros((), dtype=torch.float32, device=dev), [], 0.0

    R = q_all.shape[-1]
    local_sum = q_all.sum(dim=0)  # [R], differentiable
    local_cnt = torch.tensor([float(q_all.shape[0])], dtype=torch.float32, device=dev)

    if world_size > 1 and dist.is_initialized():
        global_sum_det = local_sum.detach().clone()
        global_cnt = local_cnt.clone()
        dist.all_reduce(global_sum_det, op=dist.ReduceOp.SUM)
        dist.all_reduce(global_cnt, op=dist.ReduceOp.SUM)
        other_sum = global_sum_det - local_sum.detach()
        q_bar = (local_sum + other_sum) / global_cnt.clamp_min(1.0)
    else:
        q_bar = local_sum / local_cnt.clamp_min(1.0)

    q_bar_safe = q_bar.clamp_min(1e-7)
    entropy = -(q_bar * torch.log(q_bar_safe)).sum()
    reg_loss = -float(beta) * entropy
    return reg_loss, [round(float(x), 4) for x in q_bar.detach().tolist()], float(entropy.detach().item())


class _DDPTrainStepWrapper(torch.nn.Module):
    """Wraps the entire K-step unroll + distill loss in a single DDP forward() call.

    Calling DDP once per backward avoids PyTorch Reducer errors when sharing weights
    across K speculative draft steps.
    """

    def __init__(self, module: TrainableQwen4ExpMTP) -> None:
        super().__init__()
        self.mtp = module

    def forward(
        self,
        ids: torch.Tensor,
        hc: torch.Tensor,
        t_ids: torch.Tensor,
        t_lps: torch.Tensor,
        prompt_len: int,
        *,
        num_draft_steps: int,
        step_weights: list[float],
        alpha: float,
        mix_mode: str,
        kl_chunk_tokens: int,
        rollout_mode: str,
        kl_checkpoint: bool = False,
        aux_reconsider_weight: float = 0.0,
        r0_anchor_weight: float = 0.0,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        res = _compute_sample_loss_and_stats(
            self.mtp,
            self.mtp,
            {
                "input_ids": ids,
                "hc_hidden_states": hc,
                "teacher_top_ids": t_ids,
                "teacher_top_logprobs": t_lps,
                "prompt_len": prompt_len,
            },
            self.mtp.lm_head_weight.device,
            num_draft_steps=num_draft_steps,
            step_weights=step_weights,
            alpha=alpha,
            mix_mode=mix_mode,
            kl_chunk_tokens=kl_chunk_tokens,
            rollout_mode=rollout_mode,
            kl_checkpoint=kl_checkpoint,
            aux_reconsider_weight=aux_reconsider_weight,
            r0_anchor_weight=r0_anchor_weight,
            is_train=True,
        )
        return res["distill_loss"], res["q_all"]


class _FP32MasterAdamW:
    """Maintains FP32 master weights for BF16 parameters so tiny LR updates never underflow BF16 ULPs."""

    def __init__(
        self,
        param_groups: list[dict[str, Any]],
        *,
        betas: tuple[float, float] = (0.9, 0.95),
    ) -> None:
        self.pairs: list[tuple[torch.nn.Parameter, torch.nn.Parameter]] = []
        master_groups: list[dict[str, Any]] = []
        for grp in param_groups:
            m_params: list[torch.nn.Parameter] = []
            for p in grp["params"]:
                if p.dtype == torch.float32:
                    m_p = p
                else:
                    m_p = torch.nn.Parameter(
                        p.detach().float().clone(), requires_grad=True
                    )
                self.pairs.append((p, m_p))
                m_params.append(m_p)
            new_grp = {k: v for k, v in grp.items() if k != "params"}
            new_grp["params"] = m_params
            master_groups.append(new_grp)
        self.optimizer = torch.optim.AdamW(master_groups, betas=betas)

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        return self.optimizer.param_groups

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p, _ in self.pairs:
            p.grad = None
        self.optimizer.zero_grad(set_to_none=set_to_none)

    def step_with_clip(self, max_norm: float) -> float:
        master_params: list[torch.nn.Parameter] = []
        for p, m_p in self.pairs:
            if p.grad is not None:
                if m_p is not p:
                    m_p.grad = p.grad.detach().float()
                master_params.append(m_p)
            else:
                if m_p is not p:
                    m_p.grad = None
        if not master_params:
            return 0.0
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(master_params, max_norm).item()
        )
        if not math.isfinite(grad_norm):
            raise RuntimeError(f"Non-finite grad_norm={grad_norm}")
        self.optimizer.step()
        with torch.no_grad():
            for p, m_p in self.pairs:
                if m_p is not p:
                    p.copy_(m_p.to(p.dtype))
        return grad_norm


def _param_uses_weight_decay(name: str, p: torch.nn.Parameter, base_wd: float) -> float:
    """Apply weight decay only to >=2D weights outside halt-gate/self-query/loop-gate."""
    if base_wd <= 0.0 or p.ndim < 2:
        return 0.0
    if name.startswith(("mtp_self_query.", "mtp_halt_gate.", "mtp_loop_gates")):
        return 0.0
    return float(base_wd)


class _ShardedFP32MasterAdamW:
    """ZeRO-1 FP32-master AdamW: shards FP32 master+m+v across DDP ranks.

    Uses greedy numel bin-packing for balanced per-rank shard memory, distributed
    global L2 gradient norm clipping, local AdamW updates on owned FP32 master
    tensors, and one contiguous BF16 broadcast per owner rank to synchronize weights.
    """

    def __init__(
        self,
        tier_specs: list[tuple[str, list[tuple[str, torch.nn.Parameter]], float, float]],
        *,
        rank: int,
        world_size: int,
        device: torch.device,
        betas: tuple[float, float] = (0.9, 0.95),
        sharded: bool = True,
    ) -> None:
        self.rank = int(rank)
        self.world_size = int(max(1, world_size))
        self.device = device
        self.sharded = bool(sharded and self.world_size > 1)
        self.tier_lrs: dict[str, float] = {
            tier: float(lr) for tier, named, lr, _ in tier_specs if named
        }

        records: list[tuple[str, str, torch.nn.Parameter, float, float]] = []
        for tier_name, named_params, lr, base_wd in tier_specs:
            for pname, p in named_params:
                eff_wd = _param_uses_weight_decay(pname, p, base_wd)
                records.append((tier_name, pname, p, float(lr), eff_wd))

        n_recs = len(records)
        owner_of = [self.rank] * n_recs
        rank_loads = [0] * self.world_size
        if self.sharded and n_recs > 0:
            order = sorted(
                range(n_recs),
                key=lambda i: (-records[i][2].numel(), i),
            )
            for idx in order:
                owner = min(range(self.world_size), key=lambda r: (rank_loads[r], r))
                owner_of[idx] = owner
                rank_loads[owner] += int(records[idx][2].numel())
        else:
            rank_loads[self.rank] = sum(rec[2].numel() for rec in records)

        self.owner_of = owner_of
        self.rank_loads = rank_loads
        self.all_params: list[torch.nn.Parameter] = [rec[2] for rec in records]
        self.owned_pairs: list[tuple[torch.nn.Parameter, torch.nn.Parameter]] = []

        bucket_map: dict[tuple[str, float, float], list[torch.nn.Parameter]] = {}
        for idx, (tier_name, _pname, p, lr, eff_wd) in enumerate(records):
            if owner_of[idx] != self.rank:
                continue
            if p.dtype == torch.float32:
                m_p = p
            else:
                m_p = torch.nn.Parameter(p.detach().float().clone(), requires_grad=True)
            self.owned_pairs.append((p, m_p))
            bucket_map.setdefault((tier_name, lr, eff_wd), []).append(m_p)

        master_groups: list[dict[str, Any]] = []
        for (tier_name, lr, eff_wd), m_params in bucket_map.items():
            if m_params:
                master_groups.append(
                    {
                        "params": m_params,
                        "lr": lr,
                        "weight_decay": eff_wd,
                        "tier": tier_name,
                    }
                )
        self.optimizer: Optional[torch.optim.AdamW] = (
            torch.optim.AdamW(master_groups, betas=betas) if master_groups else None
        )

        # Precompute contiguous BF16 broadcast layout per owner rank
        self._bf16_sync_groups: list[
            tuple[int, int, list[tuple[torch.nn.Parameter, int, int, torch.Size]]]
        ] = []
        self._raw_sync_params: list[tuple[int, torch.nn.Parameter]] = []
        if self.sharded:
            for owner in range(self.world_size):
                off = 0
                layout: list[tuple[torch.nn.Parameter, int, int, torch.Size]] = []
                for idx, rec in enumerate(records):
                    if owner_of[idx] != owner:
                        continue
                    p = rec[2]
                    if p.dtype == torch.bfloat16:
                        n = p.numel()
                        layout.append((p, off, n, p.shape))
                        off += n
                    else:
                        self._raw_sync_params.append((owner, p))
                if off > 0:
                    self._bf16_sync_groups.append((owner, off, layout))

    def set_tier_lr(self, tier: str, lr: float) -> None:
        self.tier_lrs[tier] = float(lr)
        if self.optimizer is not None:
            for grp in self.optimizer.param_groups:
                if grp.get("tier") == tier:
                    grp["lr"] = float(lr)

    def get_tier_lr(self, tier: str) -> float:
        return float(self.tier_lrs.get(tier, 0.0))

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.all_params:
            p.grad = None
        if self.optimizer is not None:
            self.optimizer.zero_grad(set_to_none=set_to_none)

    def step_with_clip(self, max_norm: float) -> float:
        owned_grads: list[torch.Tensor] = []
        for p, m_p in self.owned_pairs:
            if p.grad is not None:
                if m_p is not p:
                    m_p.grad = p.grad.detach().float()
                if m_p.grad is not None:
                    owned_grads.append(m_p.grad)
            else:
                if m_p is not p:
                    m_p.grad = None

        # Free full-model BF16 grads immediately before AdamW allocates states / sync buffer.
        fp32_owned_ids = {id(m_p) for p, m_p in self.owned_pairs if m_p is p}
        for p in self.all_params:
            if p.grad is not None and id(p) not in fp32_owned_ids:
                p.grad = None

        if owned_grads:
            local_sq = (
                torch.stack([g.detach().float().square().sum() for g in owned_grads])
                .sum()
                .reshape(1)
            )
        else:
            local_sq = torch.zeros(1, dtype=torch.float32, device=self.device)
        if self.sharded:
            dist.all_reduce(local_sq, op=dist.ReduceOp.SUM)
        grad_norm = float(local_sq.sqrt().item())
        if not math.isfinite(grad_norm):
            raise RuntimeError(f"Non-finite grad_norm={grad_norm}")

        if max_norm > 0.0 and owned_grads and grad_norm > max_norm:
            clip_coef = float(max_norm) / (grad_norm + 1e-6)
            if clip_coef < 1.0:
                for g in owned_grads:
                    g.mul_(clip_coef)

        if self.optimizer is not None:
            self.optimizer.step()

        with torch.no_grad():
            for p, m_p in self.owned_pairs:
                if m_p is not p:
                    p.copy_(m_p.to(p.dtype))
                    m_p.grad = None
                else:
                    p.grad = None

            if self.sharded:
                max_pack = max(
                    (total for _, total, _ in self._bf16_sync_groups), default=0
                )
                if max_pack > 0:
                    flat_buf = torch.empty(
                        max_pack, dtype=torch.bfloat16, device=self.device
                    )
                    for owner, total, layout in self._bf16_sync_groups:
                        buf = flat_buf[:total]
                        if self.rank == owner:
                            for p, off, n, _ in layout:
                                buf[off : off + n].copy_(p.detach().reshape(-1))
                        dist.broadcast(buf, src=owner)
                        if self.rank != owner:
                            for p, off, n, shape in layout:
                                p.data.copy_(buf[off : off + n].view(shape))
                    del flat_buf
                for owner, p in self._raw_sync_params:
                    dist.broadcast(p.data, src=owner)

        return grad_norm


def _sim_gamma_from_acc(acc_list: list[float]) -> float:
    gamma = 1.0
    prod = 1.0
    for a in acc_list:
        prod *= a
        gamma += prod
    return round(gamma, 4)


@torch.no_grad()
def evaluate_validation(
    raw_model: TrainableQwen4ExpMTP,
    val_samples: list[dict[str, Any]],
    dev: torch.device,
    rank: int,
    world_size: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    raw_model.eval()
    my_samples = val_samples[rank::world_size]
    tot_loss = 0.0
    n_eval = 0
    K = args.num_draft_steps
    R = args.loop_steps
    k_sup = [0.0] * K
    k_mix_hits = [0.0] * K
    k_mix_top2_hits = [0.0] * K
    k_rescued = [0.0] * K
    k_broken = [0.0] * K
    rk_hits_flat = [0.0] * (R * K)
    q_sum = torch.zeros((R,), dtype=torch.float32, device=dev)
    q_cnt = 0.0
    q_rec_wrong_sum = 0.0
    r0_wrong_cnt = 0.0
    q_rec_right_sum = 0.0
    r0_right_cnt = 0.0

    for s in my_samples:
        try:
            res = _compute_sample_loss_and_stats(
                raw_model,
                raw_model,
                s,
                dev,
                num_draft_steps=K,
                step_weights=args.step_weights,
                alpha=args.alpha,
                mix_mode=args.mix_mode,
                kl_chunk_tokens=args.kl_chunk_tokens,
                rollout_mode="student",
                kl_checkpoint=False,
                aux_reconsider_weight=0.0,
                is_train=False,
            )
        except ValueError:
            continue
        tot_loss += float(res["distill_loss"].item())
        n_eval += 1
        for st in res["per_k"]:
            idx = int(st["k"]) - 1
            k_sup[idx] += st["n_sup"]
            k_mix_hits[idx] += st["mix_hits"]
            k_mix_top2_hits[idx] += st["mix_top2_hits"]
            k_rescued[idx] += st["rescued"]
            k_broken[idx] += st["broken"]
            q_rec_wrong_sum += st["q_rec_wrong_sum"]
            r0_wrong_cnt += st["r0_wrong_cnt"]
            q_rec_right_sum += st["q_rec_right_sum"]
            r0_right_cnt += st["r0_right_cnt"]
            rh_list = st["round_hits"]
            for r_idx in range(R):
                val_rh = rh_list[r_idx] if r_idx < len(rh_list) else rh_list[-1]
                rk_hits_flat[r_idx * K + idx] += val_rh
        if res["q_all"] is not None:
            q_sum += res["q_all"].sum(dim=0)
            q_cnt += float(res["q_all"].shape[0])

    vec = torch.tensor(
        [
            tot_loss,
            float(n_eval),
            q_cnt,
            q_rec_wrong_sum,
            r0_wrong_cnt,
            q_rec_right_sum,
            r0_right_cnt,
        ]
        + k_sup
        + k_mix_hits
        + k_mix_top2_hits
        + k_rescued
        + k_broken
        + rk_hits_flat
        + q_sum.tolist(),
        dtype=torch.float32,
        device=dev,
    )
    if world_size > 1 and dist.is_initialized():
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)

    vals = vec.tolist()
    g_loss = vals[0] / max(vals[1], 1.0)
    g_q_cnt = max(vals[2], 1.0)
    g_q_rec_wrong = vals[3]
    g_r0_wrong = vals[4]
    g_q_rec_right = vals[5]
    g_r0_right = vals[6]
    off = 7
    g_sup = vals[off : off + K]
    g_mix = vals[off + K : off + 2 * K]
    g_top2 = vals[off + 2 * K : off + 3 * K]
    g_rescued = vals[off + 3 * K : off + 4 * K]
    g_broken = vals[off + 4 * K : off + 5 * K]
    rk_off = off + 5 * K
    g_rk = vals[rk_off : rk_off + R * K]
    q_off = rk_off + R * K
    g_q = vals[q_off : q_off + R]

    acc_per_round = [
        [round(g_rk[r_idx * K + i] / max(g_sup[i], 1.0), 4) for i in range(K)]
        for r_idx in range(R)
    ]
    acc_r0 = acc_per_round[0]
    acc_mix = [round(g_mix[i] / max(g_sup[i], 1.0), 4) for i in range(K)]
    acc_top2_mix = [round(g_top2[i] / max(g_sup[i], 1.0), 4) for i in range(K)]
    sim_gamma_per_round = [_sim_gamma_from_acc(acc_r) for acc_r in acc_per_round]
    sim_gamma_r0 = sim_gamma_per_round[0]
    sim_gamma_mix = _sim_gamma_from_acc(acc_mix)

    rescued_per_k = [int(round(x)) for x in g_rescued]
    broken_per_k = [int(round(x)) for x in g_broken]
    rescued_total = int(sum(rescued_per_k))
    broken_total = int(sum(broken_per_k))
    net_rescued_total = rescued_total - broken_total

    q_bar = [round(x / g_q_cnt, 4) for x in g_q] if R > 1 else [1.0]
    q_ent = -sum(p * math.log(max(p, 1e-7)) for p in q_bar) if R > 1 else 0.0
    raw_model.train()

    out: dict[str, Any] = {
        "val_distill_loss": round(g_loss, 4),
        "val_samples": int(round(vals[1])),
        "acc_r0": acc_r0,
        "acc_per_round": acc_per_round,
        "acc_mix": acc_mix,
        "acc_top2_mix": acc_top2_mix,
        "sim_gamma_r0": sim_gamma_r0,
        "sim_gamma_per_round": sim_gamma_per_round,
        "sim_gamma_mix": sim_gamma_mix,
        "rescued_per_k": rescued_per_k,
        "broken_per_k": broken_per_k,
        "rescued_total": rescued_total,
        "broken_total": broken_total,
        "net_rescued_total": net_rescued_total,
        "rescue_rate": round(float(rescued_total) / max(g_r0_wrong, 1.0), 4),
        "break_rate": round(float(broken_total) / max(g_r0_right, 1.0), 4),
        "q_bar": q_bar,
        "q_entropy": round(q_ent, 4),
    }
    if R >= 2:
        out["acc_r1"] = acc_per_round[1]
    if R > 1:
        out["mean_q_reconsider_on_r0_wrong"] = round(
            g_q_rec_wrong / max(g_r0_wrong, 1.0), 4
        )
        out["mean_q_reconsider_on_r0_right"] = round(
            g_q_rec_right / max(g_r0_right, 1.0), 4
        )
    return out


def _train_worker(local_rank: int, world_size: int, args: argparse.Namespace) -> None:
    dev, backend = _select_device_and_backend(local_rank)
    is_distributed = world_size > 1
    if is_distributed:
        if "RANK" not in os.environ:
            os.environ["RANK"] = str(local_rank)
            os.environ["WORLD_SIZE"] = str(world_size)
            os.environ["LOCAL_RANK"] = str(local_rank)
        dist.init_process_group(backend=backend, rank=local_rank, world_size=world_size)

    rank = dist.get_rank() if is_distributed else 0
    torch.manual_seed(args.seed + rank)
    rng = random.Random(args.seed + rank)

    loop_cfg = TrainableMTPLoopConfig(
        steps=args.loop_steps,
        mode=args.loop_mode,
        gate_type=args.gate_type,
        use_self_query=args.use_self_query,
        self_query_rank=args.self_query_rank,
        mix_mode=args.mix_mode,
        halt_bias_init=args.halt_bias_init,
        static_gate_init=args.static_gate_init,
        round_ffn_size=args.round_ffn_size,
        round_ffn_layers=args.round_ffn_layers,
        round_attn_lora_rank=args.round_attn_lora_rank,
    )
    if is_distributed:
        if rank == 0:
            raw_model = TrainableQwen4ExpMTP.from_pretrained(
                args.mtp_dir,
                args.target_model_dir,
                loop_cfg,
                init_ckpt=args.init_ckpt,
            ).to(dev)
        else:
            raw_model = TrainableQwen4ExpMTP.from_config_only(
                args.mtp_dir,
                loop_cfg,
            ).to(dev)
        dist.barrier()
        for p in raw_model.parameters():
            dist.broadcast(p.data, src=0)
        dist.barrier()
    else:
        raw_model = TrainableQwen4ExpMTP.from_pretrained(
            args.mtp_dir,
            args.target_model_dir,
            loop_cfg,
            init_ckpt=args.init_ckpt,
        ).to(dev)

    new_named, base_named, expert_named, frozen_names = (
        raw_model.trainable_parameter_groups_3tier(
            freeze_routed_experts=args.freeze_routed_experts,
            freeze_base=args.freeze_base,
            freeze_router=args.freeze_router,
        )
    )
    n_new = sum(p.numel() for _, p in new_named)
    n_base = sum(p.numel() for _, p in base_named)
    n_experts = sum(p.numel() for _, p in expert_named)
    eff_lr_experts = args.lr_experts if args.lr_experts >= 0.0 else args.lr_base
    eff_wu_experts = (
        args.warmup_steps_experts
        if args.warmup_steps_experts >= 0
        else args.warmup_steps_base
    )

    tier_specs: list[tuple[str, list[tuple[str, torch.nn.Parameter]], float, float]] = []
    if base_named:
        tier_specs.append(("base", base_named, args.lr_base, args.weight_decay))
    if expert_named:
        tier_specs.append(("experts", expert_named, eff_lr_experts, args.weight_decay))
    if new_named:
        tier_specs.append(("new", new_named, args.lr_new, args.weight_decay))

    optimizer = _ShardedFP32MasterAdamW(
        tier_specs,
        rank=rank,
        world_size=world_size,
        device=dev,
        betas=(0.9, 0.95),
        sharded=(args.zero_stage == 1 and is_distributed),
    )

    if rank == 0:
        min_load = min(optimizer.rank_loads) if optimizer.rank_loads else 0
        max_load = max(optimizer.rank_loads) if optimizer.rank_loads else 0
        print(
            f"[step2_ddp] backend={backend} world_size={world_size} dev={dev} "
            f"R={args.loop_steps} mode={args.loop_mode} gate={args.gate_type} "
            f"sq={args.use_self_query}(rank={args.self_query_rank}) mix={args.mix_mode} "
            f"rffn={args.round_ffn_size}x{args.round_ffn_layers} lora={args.round_attn_lora_rank} "
            f"zero_stage={args.zero_stage} freeze_base={args.freeze_base} "
            f"freeze_routed={args.freeze_routed_experts} freeze_router={args.freeze_router} "
            f"aux_rec={args.aux_reconsider_weight} r0_anchor={args.r0_anchor_weight} "
            f"hg_wu={args.halt_gate_warmup_steps}\n"
            f"  trainable_new={n_new:,} (lr={args.lr_new}) "
            f"trainable_base={n_base:,} (lr={args.lr_base}) "
            f"trainable_experts={n_experts:,} (lr={eff_lr_experts}) "
            f"frozen={len(frozen_names)} shard_numel=[{min_load:,}, {max_load:,}]",
            flush=True,
        )

    if is_distributed:
        wrapper = _DDPTrainStepWrapper(raw_model)
        ddp_wrapper = DDP(
            wrapper,
            device_ids=[local_rank] if dev.type in ("musa", "cuda") else None,
            find_unused_parameters=True,
        )
    else:
        ddp_wrapper = None

    train_samples = _load_shards(
        args.train_shards,
        rank=rank,
        world_size=world_size,
        max_shards=args.max_train_shards,
    )
    val_samples = (
        _load_shards(args.val_shards, rank=0, world_size=1)
        if args.val_shards is not None
        else []
    )
    if not train_samples:
        raise RuntimeError(f"No training samples found for rank={rank} in {args.train_shards}")

    source_weights = _parse_source_weights(args.source_weights)
    sample_weights = _build_sample_weights(train_samples, source_weights)

    cnt_vec = torch.tensor([float(len(train_samples))], dtype=torch.float32, device=dev)
    if is_distributed:
        dist.all_reduce(cnt_vec, op=dist.ReduceOp.SUM)
    global_train_cnt = int(round(float(cnt_vec.item())))
    steps_per_epoch = max(1, int(round(global_train_cnt / max(world_size * args.grad_accum, 1))))
    if args.eval_every_epochs > 0.0:
        effective_eval_every = max(1, int(round(args.eval_every_epochs * steps_per_epoch)))
    else:
        effective_eval_every = max(1, int(args.eval_every))

    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        src_counts: dict[str, int] = {}
        for item in train_samples:
            src_name = str(item.get("source", "unknown"))
            src_counts[src_name] = src_counts.get(src_name, 0) + 1
        print(
            f"[step2_ddp] loaded local_train={len(train_samples)} (global={global_train_cnt}, "
            f"world={world_size}) val={len(val_samples)} steps_per_epoch={steps_per_epoch} "
            f"effective_eval_every={effective_eval_every} early_stop_patience={args.early_stop_patience}\n"
            f"  rank0_sources={src_counts} source_weights={source_weights}",
            flush=True,
        )

    metrics_path = args.out_dir / "metrics.jsonl"
    best_val_loss = float("inf")
    best_sim_gamma = -1.0
    no_improve_evals = 0
    best_ckpt_path = args.out_dir / "best_mtp.safetensors"
    best_gamma_ckpt_path = args.out_dir / "best_gamma_mtp.safetensors"

    # Initial step-0 validation baseline
    if val_samples:
        v0 = evaluate_validation(raw_model, val_samples, dev, rank, world_size, args)
        if rank == 0:
            rec0 = {"step": 0, **v0}
            with metrics_path.open("w", encoding="utf-8") as f:
                f.write(json.dumps(rec0) + "\n")
            try:
                os.chmod(str(metrics_path), 0o644)
            except OSError:
                pass
            print(f"[VAL step=0] {json.dumps(v0)}", flush=True)
            if args.init_ckpt is not None:
                best_val_loss = float(v0["val_distill_loss"])
                best_sim_gamma = float(v0.get("sim_gamma_mix", -1.0))
                state_init = raw_model.export_mtp_state_dict(
                    args.mtp_dir, include_indexer=True
                )
                save_file(state_init, str(best_ckpt_path))
                save_file(state_init, str(best_gamma_ckpt_path))
                meta0 = {
                    "best_step": 0,
                    "best_val_distill_loss": best_val_loss,
                    "world_size": world_size,
                    "backend": backend,
                    "loop_cfg": loop_cfg.__dict__,
                    "val_metrics": v0,
                    "max_mem_gb": round(_max_mem_gb(dev), 2),
                }
                meta0_g = {
                    "best_gamma_step": 0,
                    "best_sim_gamma_mix": best_sim_gamma,
                    "world_size": world_size,
                    "backend": backend,
                    "loop_cfg": loop_cfg.__dict__,
                    "val_metrics": v0,
                    "max_mem_gb": round(_max_mem_gb(dev), 2),
                }
                meta_p0 = args.out_dir / "train_meta.json"
                meta_gp0 = args.out_dir / "train_meta_best_gamma.json"
                meta_p0.write_text(json.dumps(meta0, indent=2) + "\n", encoding="utf-8")
                meta_gp0.write_text(json.dumps(meta0_g, indent=2) + "\n", encoding="utf-8")
                for p_mod in (best_ckpt_path, best_gamma_ckpt_path, meta_p0, meta_gp0):
                    try:
                        os.chmod(str(p_mod), 0o644)
                    except OSError:
                        pass
                print(
                    f"  -> Seeded warm-start step=0 baseline (val_loss={best_val_loss:.4f}, sim_gamma_mix={best_sim_gamma:.4f})",
                    flush=True,
                )

    raw_model.train()

    def _make_epoch_indices() -> list[int]:
        if sample_weights is None:
            idxs = list(range(len(train_samples)))
            rng.shuffle(idxs)
            return idxs
        idxs = rng.choices(range(len(train_samples)), weights=sample_weights, k=len(train_samples))
        rng.shuffle(idxs)
        return idxs

    indices = _make_epoch_indices()
    cursor = 0

    def _next_sample_for_rank() -> dict[str, Any]:
        nonlocal indices, cursor
        if cursor >= len(indices):
            indices = _make_epoch_indices()
            cursor = 0
        s_idx = indices[cursor]
        cursor += 1
        return train_samples[s_idx]

    for step in range(1, args.max_steps + 1):
        t_step = time.perf_counter()
        # Differential cosine LR schedule with separate warmup for base, experts, and new
        if base_named:
            optimizer.set_tier_lr(
                "base",
                args.lr_base
                * _cosine_lr_multiplier(step - 1, args.warmup_steps_base, args.max_steps),
            )
        if expert_named:
            optimizer.set_tier_lr(
                "experts",
                eff_lr_experts
                * _cosine_lr_multiplier(step - 1, eff_wu_experts, args.max_steps),
            )
        if new_named:
            optimizer.set_tier_lr(
                "new",
                args.lr_new
                * _cosine_lr_multiplier(step - 1, args.warmup_steps_new, args.max_steps),
            )

        optimizer.zero_grad(set_to_none=True)
        step_distill_sum = 0.0
        step_reg_sum = 0.0
        last_q_bar: list[float] = []
        last_q_ent = 0.0

        for micro in range(args.grad_accum):
            sample = _next_sample_for_rank()
            use_no_sync = is_distributed and (micro < args.grad_accum - 1)
            ctx = ddp_wrapper.no_sync() if (is_distributed and use_no_sync) else torch.enable_grad()
            with ctx:
                if is_distributed:
                    distill_loss, q_all = ddp_wrapper(
                        sample["input_ids"],
                        sample["hc_hidden_states"],
                        sample["teacher_top_ids"],
                        sample["teacher_top_logprobs"],
                        int(sample["prompt_len"]),
                        num_draft_steps=args.num_draft_steps,
                        step_weights=args.step_weights,
                        alpha=args.alpha,
                        mix_mode=args.mix_mode,
                        kl_chunk_tokens=args.kl_chunk_tokens,
                        rollout_mode=args.rollout_mode,
                        kl_checkpoint=args.kl_checkpoint,
                        aux_reconsider_weight=args.aux_reconsider_weight,
                        r0_anchor_weight=args.r0_anchor_weight,
                    )
                else:
                    res = _compute_sample_loss_and_stats(
                        raw_model,
                        raw_model,
                        sample,
                        dev,
                        num_draft_steps=args.num_draft_steps,
                        step_weights=args.step_weights,
                        alpha=args.alpha,
                        mix_mode=args.mix_mode,
                        kl_chunk_tokens=args.kl_chunk_tokens,
                        rollout_mode=args.rollout_mode,
                        kl_checkpoint=args.kl_checkpoint,
                        aux_reconsider_weight=args.aux_reconsider_weight,
                        r0_anchor_weight=args.r0_anchor_weight,
                        is_train=True,
                    )
                    distill_loss = res["distill_loss"]
                    q_all = res["q_all"]
                reg_loss, q_bar, q_ent = _compute_global_entropy_reg(
                    q_all, args.beta, world_size, dev
                )
                total_loss = (distill_loss + reg_loss) / float(args.grad_accum)
                total_loss.backward()
                step_distill_sum += float(distill_loss.detach().item()) / float(args.grad_accum)
                step_reg_sum += float(reg_loss.detach().item()) / float(args.grad_accum)
                last_q_bar = q_bar
                last_q_ent = q_ent

        if args.halt_gate_warmup_steps > 0 and step <= args.halt_gate_warmup_steps:
            if raw_model.mtp_halt_gate is not None:
                for p_hg in raw_model.mtp_halt_gate.parameters():
                    p_hg.grad = None
        grad_norm = optimizer.step_with_clip(args.grad_clip)
        _synchronize_device(dev)

        loss_vec = torch.tensor(
            [step_distill_sum, step_reg_sum], dtype=torch.float32, device=dev
        )
        if is_distributed:
            dist.all_reduce(loss_vec, op=dist.ReduceOp.AVG)

        if rank == 0 and (step % args.log_every == 0 or step == 1 or step == args.max_steps):
            dt = time.perf_counter() - t_step
            row = {
                "step": step,
                "distill_loss": round(float(loss_vec[0].item()), 4),
                "reg_loss": round(float(loss_vec[1].item()), 5),
                "grad_norm": round(grad_norm, 3),
                "q_bar": last_q_bar,
                "q_entropy": round(last_q_ent, 4),
                "lr_base": round(optimizer.get_tier_lr("base"), 8),
                "lr_experts": round(optimizer.get_tier_lr("experts"), 8),
                "lr_new": round(optimizer.get_tier_lr("new"), 7),
                "step_s": round(dt, 2),
                "max_mem_gb": round(_max_mem_gb(dev), 2),
            }
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(
                f"[TRAIN step={step}/{args.max_steps}] distill={row['distill_loss']:.4f} "
                f"reg={row['reg_loss']:.5f} q_bar={last_q_bar} H={row['q_entropy']:.3f} "
                f"gnorm={row['grad_norm']:.2f} mem={row['max_mem_gb']}GB ({dt:.2f}s)",
                flush=True,
            )

        if val_samples and (step % effective_eval_every == 0 or step == args.max_steps):
            vstat = evaluate_validation(raw_model, val_samples, dev, rank, world_size, args)
            should_stop = 0
            if rank == 0:
                rec = {"step": step, **vstat}
                with metrics_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"[VAL step={step}] {json.dumps(vstat)}", flush=True)
                state_out: Optional[dict[str, torch.Tensor]] = None
                if vstat["val_distill_loss"] <= best_val_loss:
                    best_val_loss = vstat["val_distill_loss"]
                    state_out = raw_model.export_mtp_state_dict(
                        args.mtp_dir, include_indexer=True
                    )
                    save_file(state_out, str(best_ckpt_path))
                    meta = {
                        "best_step": step,
                        "best_val_distill_loss": best_val_loss,
                        "world_size": world_size,
                        "backend": backend,
                        "loop_cfg": loop_cfg.__dict__,
                        "val_metrics": vstat,
                        "max_mem_gb": round(_max_mem_gb(dev), 2),
                    }
                    meta_p = args.out_dir / "train_meta.json"
                    meta_p.write_text(
                        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
                    )
                    try:
                        os.chmod(str(best_ckpt_path), 0o644)
                        os.chmod(str(meta_p), 0o644)
                    except OSError:
                        pass
                    print(
                        f"  -> Saved best checkpoint ({len(state_out)} tensors) to {best_ckpt_path}",
                        flush=True,
                    )

                cur_gamma = float(vstat.get("sim_gamma_mix", -1.0))
                if cur_gamma > best_sim_gamma + 1e-4:
                    no_improve_evals = 0
                else:
                    no_improve_evals += 1
                if cur_gamma >= best_sim_gamma:
                    best_sim_gamma = cur_gamma
                    if state_out is None:
                        state_out = raw_model.export_mtp_state_dict(
                            args.mtp_dir, include_indexer=True
                        )
                    save_file(state_out, str(best_gamma_ckpt_path))
                    meta_g = {
                        "best_gamma_step": step,
                        "best_sim_gamma_mix": best_sim_gamma,
                        "world_size": world_size,
                        "backend": backend,
                        "loop_cfg": loop_cfg.__dict__,
                        "val_metrics": vstat,
                        "max_mem_gb": round(_max_mem_gb(dev), 2),
                    }
                    meta_gp = args.out_dir / "train_meta_best_gamma.json"
                    meta_gp.write_text(
                        json.dumps(meta_g, indent=2) + "\n", encoding="utf-8"
                    )
                    try:
                        os.chmod(str(best_gamma_ckpt_path), 0o644)
                        os.chmod(str(meta_gp), 0o644)
                    except OSError:
                        pass
                    print(
                        f"  -> Saved best-gamma checkpoint (sim_gamma_mix={best_sim_gamma:.4f}) to {best_gamma_ckpt_path}",
                        flush=True,
                    )
                if args.early_stop_patience > 0 and no_improve_evals >= args.early_stop_patience:
                    should_stop = 1
                    print(
                        f"[EARLY_STOP step={step}] no sim_gamma_mix improvement for {no_improve_evals} evals "
                        f"(best={best_sim_gamma:.4f})",
                        flush=True,
                    )

            if is_distributed and args.early_stop_patience > 0:
                stop_t = torch.tensor([should_stop], dtype=torch.int32, device=dev)
                dist.broadcast(stop_t, src=0)
                should_stop = int(stop_t.item())
            if should_stop:
                break

    if rank == 0 and not best_ckpt_path.exists():
        state_out = raw_model.export_mtp_state_dict(args.mtp_dir, include_indexer=True)
        save_file(state_out, str(best_ckpt_path))
        save_file(state_out, str(best_gamma_ckpt_path))
        meta = {
            "best_step": args.max_steps,
            "world_size": world_size,
            "backend": backend,
            "loop_cfg": loop_cfg.__dict__,
            "max_mem_gb": round(_max_mem_gb(dev), 2),
        }
        (args.out_dir / "train_meta.json").write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
        )
        try:
            os.chmod(str(metrics_path), 0o644)
        except OSError:
            pass

    if is_distributed:
        dist.barrier()
        dist.destroy_process_group()


def _spawn_entry(local_rank: int, world_size: int, args: argparse.Namespace) -> None:
    _train_worker(local_rank, world_size, args)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mtp-dir", type=pathlib.Path, default=pathlib.Path("/h/looped_mtp/qfn_mtp_bf16")
    )
    ap.add_argument(
        "--target-model-dir",
        type=pathlib.Path,
        default=pathlib.Path("/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"),
    )
    ap.add_argument("--init-ckpt", type=pathlib.Path, default=None)
    ap.add_argument("--train-shards", nargs="+", type=pathlib.Path, required=True)
    ap.add_argument("--val-shards", type=pathlib.Path, default=None)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)

    ap.add_argument("--nproc", type=int, default=1)
    ap.add_argument("--master-addr", default="127.0.0.1")
    ap.add_argument("--master-port", type=int, default=29561)

    ap.add_argument("--loop-steps", type=int, default=2)
    ap.add_argument(
        "--loop-mode",
        choices=[
            "dense_shared",
            "ffn",
            "full",
            "dual_full",
            "dense_heavy_attn",
            "dense_heavy_ffn",
        ],
        default="dense_shared",
    )
    ap.add_argument("--gate-type", choices=["static", "dynamic_sb"], default="dynamic_sb")
    ap.add_argument("--use-self-query", action="store_true")
    ap.add_argument("--self-query-rank", type=int, default=640)
    ap.add_argument("--mix-mode", choices=["hidden", "logits", "probs"], default="hidden")
    ap.add_argument("--halt-bias-init", type=float, default=2.0)
    ap.add_argument("--static-gate-init", type=float, default=0.05)
    ap.add_argument("--round-ffn-size", type=int, default=0)
    ap.add_argument("--round-ffn-layers", type=int, default=1)
    ap.add_argument("--round-attn-lora-rank", type=int, default=0)

    ap.add_argument("--num-draft-steps", type=int, default=3)
    ap.add_argument("--step-weights", nargs="+", type=float, default=[1.0, 0.7, 0.5])
    ap.add_argument("--alpha", type=float, default=0.7)
    ap.add_argument("--beta", type=float, default=0.02)
    ap.add_argument("--aux-reconsider-weight", type=float, default=0.0)
    ap.add_argument(
        "--r0-anchor-weight",
        type=float,
        default=0.0,
        help="Auxiliary Round-0 KL preservation anchor weight when unfreezing base weights",
    )
    ap.add_argument(
        "--halt-gate-warmup-steps",
        type=int,
        default=0,
        help="Freeze mtp_halt_gate gradients for the first N optimizer steps so Round-1 catches up before gating",
    )
    ap.add_argument("--rollout-mode", choices=["teacher", "student"], default="teacher")
    ap.add_argument("--kl-chunk-tokens", type=int, default=128)
    ap.add_argument("--kl-checkpoint", action="store_true")
    ap.add_argument("--freeze-routed-experts", action="store_true")
    ap.add_argument("--freeze-base", action="store_true")
    ap.add_argument("--freeze-router", action="store_true")

    ap.add_argument("--max-steps", type=int, default=100)
    ap.add_argument("--max-train-shards", type=int, default=0)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr-base", type=float, default=2e-5)
    ap.add_argument("--lr-experts", type=float, default=-1.0)
    ap.add_argument("--lr-new", type=float, default=5e-4)
    ap.add_argument("--warmup-steps-base", type=int, default=20)
    ap.add_argument("--warmup-steps-experts", type=int, default=-1)
    ap.add_argument("--warmup-steps-new", type=int, default=10)
    ap.add_argument("--zero-stage", type=int, choices=[0, 1], default=1)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--log-every", type=int, default=1)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--eval-every-epochs", type=float, default=0.0)
    ap.add_argument("--early-stop-patience", type=int, default=0)
    ap.add_argument("--source-weights", type=str, default=None)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    # Check whether launched via torchrun (LOCAL_RANK/WORLD_SIZE set) or standalone --nproc
    if "LOCAL_RANK" in os.environ and "WORLD_SIZE" in os.environ:
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        _train_worker(local_rank, world_size, args)
    elif args.nproc > 1:
        os.environ.setdefault("MASTER_ADDR", args.master_addr)
        os.environ.setdefault("MASTER_PORT", str(args.master_port))
        mp.spawn(_spawn_entry, args=(args.nproc, args), nprocs=args.nproc, join=True)
    else:
        _train_worker(0, 1, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
