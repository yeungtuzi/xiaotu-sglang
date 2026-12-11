#!/usr/bin/env python3
"""Stage 2: 8-GPU MCCL DDP Paired Control vs Parallel Reconsideration Distillation for Qwen3.8-27B MTP.

Strictly paired on the same 50K shards, source weights, seed, optimizer schedule, and
exact response-only Loss Masking:
- `--mode control`: Distills 1-pass Dense MTP (K-step unrolling, forward KL against full 248K teacher).
- `--mode pr`: Distills Parallel Reconsideration (mtp.layers.0 + MTPSelfQuery + shared HaltGate +
  exact ReconsiderationKV), optimizing L_r1 + L_mix + residual L_rescue (with detached R=1 backbone
  features for PR branch so R=1 stays non-destructive) + calibrated L_halt + global entropy reg.
- Includes exact offline SGLang Tree Simulator evaluating native vs Control vs PR across 32K/64K/248K
  draft vocabs and M=16/M=24 tree budgets on val_1k.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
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
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from safetensors.torch import save_file

from model_trainable_qwen38_mtp import TrainableQwen38MTP


MODEL_DIR_DEFAULT = pathlib.Path("/data/models/Qwen/Qwen3.8-27B-FP8")


def _select_device_and_backend(local_rank: int) -> tuple[torch.device, str]:
    try:
        import torch_musa  # noqa: F401
    except Exception:
        pass
    if hasattr(torch, "musa") and torch.musa.is_available():
        torch.musa.set_device(local_rank)
        backend = "mccl" if getattr(dist, "is_mccl_available", lambda: False)() else "gloo"
        return torch.device(f"musa:{local_rank}"), backend
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        return torch.device(f"cuda:{local_rank}"), "nccl"
    return torch.device("cpu"), "gloo"


def _sync_dev(dev: torch.device) -> None:
    if dev.type == "musa" and hasattr(torch, "musa"):
        torch.musa.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


def _max_mem_gb(dev: torch.device) -> float:
    if dev.type == "musa" and hasattr(torch, "musa"):
        return float(torch.musa.max_memory_allocated() / (1024**3))
    if dev.type == "cuda":
        return float(torch.cuda.max_memory_allocated() / (1024**3))
    return 0.0


def _parse_source_weights(spec: Optional[str]) -> dict[str, float]:
    if not spec or not str(spec).strip():
        return {}
    s = str(spec).strip()
    if s.startswith("{"):
        return {str(k): float(v) for k, v in json.loads(s).items() if float(v) > 0}
    out: dict[str, float] = {}
    for part in s.split(","):
        part = part.strip()
        if "=" in part:
            k, v = part.split("=", 1)
            fv = float(v.strip())
            if fv > 0:
                out[k.strip()] = fv
    return out


def _shard_sort_key(p: pathlib.Path) -> tuple[int, str]:
    m = re.search(r"(\d+)\.pt$", p.name)
    return (int(m.group(1)) if m else 0, p.name)


def _load_shards(
    shards_dirs: list[pathlib.Path],
    *,
    rank: int,
    world_size: int,
    max_shards: int = 0,
) -> list[dict[str, Any]]:
    shard_files: list[pathlib.Path] = []
    for d in shards_dirs:
        mf = d / "manifest.json"
        if mf.exists():
            data = json.loads(mf.read_text(encoding="utf-8"))
            paths = [pathlib.Path(p) for p in data.get("shards", []) if pathlib.Path(p).exists()]
            if paths:
                shard_files.extend(paths)
                continue
        shard_files.extend(sorted(d.glob("shard_*.pt"), key=_shard_sort_key))

    if max_shards > 0:
        shard_files = shard_files[:max_shards]

    samples: list[dict[str, Any]] = []
    if world_size > 1 and len(shard_files) >= 2 * world_size:
        for i, sp in enumerate(shard_files):
            if (i % world_size) == rank:
                payload = torch.load(str(sp), map_location="cpu", weights_only=False)
                for s in payload.get("samples", []):
                    if "hidden_states" in s:
                        samples.append(s)
        return samples

    g_idx = 0
    for sp in shard_files:
        payload = torch.load(str(sp), map_location="cpu", weights_only=False)
        for s in payload.get("samples", []):
            if "hidden_states" not in s:
                continue
            if world_size <= 1 or (g_idx % world_size) == rank:
                samples.append(s)
            g_idx += 1
    return samples


def _cosine_lr(step: int, warmup: int, total: int) -> float:
    if total <= 1:
        return 1.0
    if warmup > 0 and step < warmup:
        return max(0.05, float(step + 1) / float(warmup))
    prog = min(max(float(step - warmup) / float(max(total - warmup, 1)), 0.0), 1.0)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))


class _FP32MasterAdamW:
    """Maintains FP32 master weights & moments for BF16 parameters (~5.1 GB for 425M params)."""

    def __init__(
        self,
        param_groups: list[dict[str, Any]],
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
                    m_p = torch.nn.Parameter(p.detach().float().clone(), requires_grad=True)
                self.pairs.append((p, m_p))
                m_params.append(m_p)
            ng = {k: v for k, v in grp.items() if k != "params"}
            ng["params"] = m_params
            master_groups.append(ng)
        self.optimizer = torch.optim.AdamW(master_groups, betas=betas)

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p, _ in self.pairs:
            p.grad = None
        self.optimizer.zero_grad(set_to_none=set_to_none)

    def set_group_lr(self, name: str, lr: float) -> None:
        for grp in self.optimizer.param_groups:
            if grp.get("name") == name:
                grp["lr"] = float(lr)

    def get_group_lr(self, name: str) -> float:
        for grp in self.optimizer.param_groups:
            if grp.get("name") == name:
                return float(grp["lr"])
        return 0.0

    def check_and_step(
        self,
        max_norm: float,
        *,
        dev: torch.device,
        is_dist: bool,
        step: int = 0,
        loss_val: float = 0.0,
    ) -> tuple[float, bool]:
        m_params: list[torch.nn.Parameter] = []
        for p, m_p in self.pairs:
            if p.grad is not None:
                if m_p is not p:
                    m_p.grad = p.grad.detach().float()
                m_params.append(m_p)
            elif m_p is not p:
                m_p.grad = None
        if not m_params:
            return 0.0, False
        gn = float(torch.nn.utils.clip_grad_norm_(m_params, max_norm).item())
        local_ok = 1 if math.isfinite(gn) else 0
        global_ok = local_ok
        if is_dist and dist.is_initialized():
            ok_t = torch.tensor([local_ok], device=dev, dtype=torch.int32)
            dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
            global_ok = int(ok_t.item())
        if global_ok == 0:
            bad_info: list[str] = []
            for p, _ in self.pairs:
                g = p.grad
                if g is not None and not bool(torch.isfinite(g).all().item()):
                    n_nan = int(torch.isnan(g).sum().item())
                    n_inf = int(torch.isinf(g).sum().item())
                    pname = getattr(p, "_param_name", str(tuple(p.shape)))
                    bad_info.append(f"{pname}(shape={tuple(p.shape)},nan={n_nan},inf={n_inf})")
            r = dist.get_rank() if (is_dist and dist.is_initialized()) else 0
            if bad_info or local_ok == 0 or r == 0:
                print(
                    f"[NONFINITE_GRAD step={step} rank={r}] gn={gn} loss={loss_val:.4f} bad_params={bad_info}",
                    flush=True,
                )
            self.zero_grad(set_to_none=True)
            return gn, True
        self.optimizer.step()
        with torch.no_grad():
            for p, m_p in self.pairs:
                if m_p is not p:
                    p.copy_(m_p.to(p.dtype))
        return gn, False

    def step_with_clip(self, max_norm: float) -> float:
        gn, skipped = self.check_and_step(max_norm, dev=torch.device("cpu"), is_dist=False)
        if skipped:
            raise RuntimeError(f"Non-finite grad_norm={gn}")
        return gn


def _chunked_kl_control(
    f_resp: torch.Tensor,  # [N, H]
    lm_head_weight: torch.Tensor,  # [V, H]
    tid_resp: torch.Tensor,  # [N, M]
    tlp_resp: torch.Tensor,  # [N, M]
    chunk_tokens: int = 128,
) -> tuple[torch.Tensor, float]:
    N = f_resp.shape[0]
    kl_sum = f_resp.new_zeros((), dtype=torch.float32)
    top1_hits = 0.0
    for s in range(0, N, chunk_tokens):
        e = min(s + chunk_tokens, N)
        f_ch = f_resp[s:e]
        tid_ch = tid_resp[s:e].clamp_min(0).long()
        tlp_ch = tlp_resp[s:e].float()

        p_teach = torch.exp(tlp_ch)
        p_teach = p_teach / p_teach.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        log_p_teach = torch.log(p_teach.clamp_min(1e-9))

        logits = F.linear(f_ch.to(lm_head_weight.dtype), lm_head_weight).float()
        lp = F.log_softmax(logits, dim=-1)
        stud_lp = lp.gather(-1, tid_ch)
        kl_sum = kl_sum + (p_teach * (log_p_teach - stud_lp)).sum(dim=-1).sum()
        top1_hits += float((logits.detach().argmax(dim=-1) == tid_ch[:, 0]).sum().item())
    return kl_sum / float(max(N, 1)), top1_hits / float(max(N, 1))


def _chunked_kl_pr(
    f_r1_resp: torch.Tensor,  # [N, H]
    f_pr_resp: torch.Tensor,  # [N, H]
    halt_logit_resp: torch.Tensor,  # [N]
    lm_head_weight: torch.Tensor,  # [V, H]
    tid_resp: torch.Tensor,  # [N, M]
    tlp_resp: torch.Tensor,  # [N, M]
    *,
    alpha_r1: float,
    alpha_mix: float,
    alpha_rescue: float,
    alpha_halt: float,
    chunk_tokens: int = 128,
) -> dict[str, Any]:
    N = f_r1_resp.shape[0]
    p_halt = torch.sigmoid(halt_logit_resp.float())  # [N]
    q1 = p_halt.clamp(1e-4, 1.0 - 1e-4)
    q2 = (1.0 - p_halt).clamp(1e-4, 1.0 - 1e-4)

    loss_r1_sum = f_r1_resp.new_zeros((), dtype=torch.float32)
    loss_mix_sum = f_r1_resp.new_zeros((), dtype=torch.float32)
    loss_rescue_sum = f_r1_resp.new_zeros((), dtype=torch.float32)
    rescue_w_sum = 0.0
    loss_halt_sum = f_r1_resp.new_zeros((), dtype=torch.float32)

    r1_hits = 0.0
    pr_rescued = 0.0
    miss_cnt = 0.0

    for s in range(0, N, chunk_tokens):
        e = min(s + chunk_tokens, N)
        f1_ch = f_r1_resp[s:e]
        f2_ch = f_pr_resp[s:e]
        hl_ch = halt_logit_resp[s:e].float()
        q1_ch = q1[s:e].unsqueeze(-1)
        q2_ch = q2[s:e].unsqueeze(-1)
        tid_ch = tid_resp[s:e].clamp_min(0).long()
        tlp_ch = tlp_resp[s:e].float()

        p_teach = torch.exp(tlp_ch)
        p_teach = p_teach / p_teach.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        log_p_teach = torch.log(p_teach.clamp_min(1e-9))

        z1 = F.linear(f1_ch.to(lm_head_weight.dtype), lm_head_weight).float()
        lp1 = F.log_softmax(z1, dim=-1)
        z2 = F.linear(f2_ch.to(lm_head_weight.dtype), lm_head_weight).float()
        lp2 = F.log_softmax(z2, dim=-1)

        s_lp1 = lp1.gather(-1, tid_ch)
        s_lp2 = lp2.gather(-1, tid_ch)
        kl1_tok = (p_teach * (log_p_teach - s_lp1)).sum(dim=-1)
        loss_r1_sum = loss_r1_sum + kl1_tok.sum()

        # Probability-space mixture logsumexp([log(q1)+lp1, log(q2)+lp2]) over full vocab
        lp_mix = torch.logsumexp(
            torch.stack([torch.log(q1_ch) + lp1, torch.log(q2_ch) + lp2], dim=0), dim=0
        )
        s_lp_mix = lp_mix.gather(-1, tid_ch)
        kl_mix_tok = (p_teach * (log_p_teach - s_lp_mix)).sum(dim=-1)
        loss_mix_sum = loss_mix_sum + kl_mix_tok.sum()

        # Residual rescue objective: suppress R=1's argmax when it misses or has residual entropy,
        # pushing PR branch toward missed alternative tokens.
        r1_top1 = z1.detach().argmax(dim=-1)  # [C]
        r1_top2 = z1.detach().topk(2, dim=-1).indices  # [C, 2]
        r2_top1 = z2.detach().argmax(dim=-1)
        t_top1 = tid_ch[:, 0]

        r1_hit1 = r1_top1 == t_top1
        r1_hit2 = (r1_top2 == t_top1.unsqueeze(-1)).any(dim=-1)
        r1_hits += float(r1_hit1.sum().item())
        miss_cnt += float((~r1_hit1).sum().item())
        pr_rescued += float(((~r1_hit1) & (r2_top1 == t_top1)).sum().item())

        p1_on_t1 = torch.exp(s_lp1[:, 0].detach())
        in_r1_top2 = (tid_ch.unsqueeze(-1) == r1_top2.unsqueeze(1)).any(dim=-1)
        mask_keep = ~in_r1_top2
        p_rem = p_teach * mask_keep.float()
        rem_sum = p_rem.sum(dim=-1, keepdim=True)
        has_rem = rem_sum.squeeze(-1) > 1e-4
        p_res = p_rem / rem_sum.clamp_min(1e-9)
        log_p_res = torch.log(p_res.clamp_min(1e-9))
        kl2_res_tok = (p_res * (log_p_res - s_lp2)).sum(dim=-1)
        w_err = torch.where(
            r1_hit2,
            torch.full_like(p1_on_t1, 0.05),
            (1.0 - p1_on_t1).clamp(0.15, 1.0),
        ) * has_rem.float()
        loss_rescue_sum = loss_rescue_sum + (w_err * kl2_res_tok).sum()
        rescue_w_sum += float(w_err.sum().item())

        # Calibrated HaltGate target: 1 if R=1 top-2 covers teacher top-1 (PR not needed), else 0.
        y_halt = r1_hit2.float()
        loss_halt_sum = loss_halt_sum + F.binary_cross_entropy_with_logits(
            hl_ch, y_halt, reduction="sum"
        )

    denom = float(max(N, 1))
    l_r1 = loss_r1_sum / denom
    l_mix = loss_mix_sum / denom
    l_rescue = loss_rescue_sum / max(rescue_w_sum, 1.0)
    l_halt = loss_halt_sum / denom
    total = (
        alpha_r1 * l_r1
        + alpha_mix * l_mix
        + alpha_rescue * l_rescue
        + alpha_halt * l_halt
    )
    return {
        "loss": total,
        "l_r1": float(l_r1.detach().item()),
        "l_mix": float(l_mix.detach().item()),
        "l_rescue": float(l_rescue.detach().item()),
        "l_halt": float(l_halt.detach().item()),
        "p_halt_mean": p_halt.mean(),
        "r1_acc": r1_hits / denom,
        "pr_rescued": pr_rescued,
        "r1_missed": miss_cnt,
    }


def _chunked_kl_pr_v2(
    f_r1_resp: torch.Tensor,  # [N, H]
    f_pr_resp: torch.Tensor,  # [N, H]
    halt_logit_resp: torch.Tensor,  # [N]
    lm_head_weight: torch.Tensor,  # [V, H]
    tid_resp: torch.Tensor,  # [N, M]
    tlp_resp: torch.Tensor,  # [N, M]
    *,
    alpha_rescue: float,
    alpha_dup: float,
    alpha_halt: float,
    halt_neg_weight: float,
    chunk_tokens: int = 128,
) -> dict[str, Any]:
    """Pure residual KL + explicit anti-duplication penalty + class-balanced HaltGate BCE."""
    N = f_r1_resp.shape[0]
    p_halt = torch.sigmoid(halt_logit_resp.float())

    loss_rescue_sum = f_r1_resp.new_zeros((), dtype=torch.float32)
    rescue_w_sum = 0.0
    loss_dup_sum = f_r1_resp.new_zeros((), dtype=torch.float32)
    loss_halt_sum = f_r1_resp.new_zeros((), dtype=torch.float32)
    halt_w_sum = 0.0

    r1_hits = 0.0
    pr_rescued = 0.0
    miss_cnt = 0.0

    for s in range(0, N, chunk_tokens):
        e = min(s + chunk_tokens, N)
        f1_ch = f_r1_resp[s:e]
        f2_ch = f_pr_resp[s:e]
        hl_ch = halt_logit_resp[s:e].float()
        tid_ch = tid_resp[s:e].clamp_min(0).long()
        tlp_ch = tlp_resp[s:e].float()

        with torch.no_grad():
            p_teach = torch.exp(tlp_ch)
            p_teach = p_teach / p_teach.sum(dim=-1, keepdim=True).clamp_min(1e-9)

            z1 = F.linear(f1_ch.to(lm_head_weight.dtype), lm_head_weight).float()
            r1_top1 = z1.argmax(dim=-1)
            r1_top2 = z1.topk(2, dim=-1).indices  # [C, 2]
            t_top1 = tid_ch[:, 0]

            r1_hit1 = r1_top1 == t_top1
            r1_hit2 = (r1_top2 == t_top1.unsqueeze(-1)).any(dim=-1)

            in_r1_top2 = (tid_ch.unsqueeze(-1) == r1_top2.unsqueeze(1)).any(dim=-1)
            p_rem = p_teach * (~in_r1_top2).float()
            rem_sum = p_rem.sum(dim=-1, keepdim=True)
            has_rem = rem_sum.squeeze(-1) > 1e-4
            p_res = p_rem / rem_sum.clamp_min(1e-9)
            log_p_res = torch.log(p_res.clamp_min(1e-9))

            soft_hit_w = 0.25 * (rem_sum.squeeze(-1) / 0.5).clamp(max=1.0)
            w_err = torch.where(r1_hit2, soft_hit_w, torch.ones_like(soft_hit_w)) * has_rem.float()

            y_halt = r1_hit2.float()
            w_halt = torch.where(
                r1_hit2,
                torch.ones_like(y_halt),
                torch.full_like(y_halt, float(halt_neg_weight)),
            )

        z2 = F.linear(f2_ch.to(lm_head_weight.dtype), lm_head_weight).float()
        lp2 = F.log_softmax(z2, dim=-1)
        s_lp2 = lp2.gather(-1, tid_ch)

        kl2_res_tok = (p_res * (log_p_res - s_lp2)).sum(dim=-1)
        loss_rescue_sum = loss_rescue_sum + (w_err * kl2_res_tok).sum()
        rescue_w_sum += float(w_err.sum().item())

        fill_v = (z2.detach().amin(dim=-1, keepdim=True) - 100.0).expand_as(r1_top2)
        z2_masked = z2.scatter(-1, r1_top2, fill_v)
        l_dup_tok = (
            torch.logsumexp(z2, dim=-1) - torch.logsumexp(z2_masked, dim=-1)
        ).clamp_min(0.0)
        loss_dup_sum = loss_dup_sum + l_dup_tok.sum()

        bce_raw = F.binary_cross_entropy_with_logits(hl_ch, y_halt, reduction="none")
        loss_halt_sum = loss_halt_sum + (w_halt * bce_raw).sum()
        halt_w_sum += float(w_halt.sum().item())

        with torch.no_grad():
            r2_top2 = z2.detach().topk(2, dim=-1).indices
            r1_hits += float(r1_hit1.sum().item())
            miss_cnt += float((~r1_hit1).sum().item())
            pr_rescued += float(
                ((~r1_hit2) & (r2_top2 == t_top1.unsqueeze(-1)).any(dim=-1)).sum().item()
            )

    denom = float(max(N, 1))
    l_rescue = loss_rescue_sum / max(rescue_w_sum, 1.0)
    l_dup = loss_dup_sum / denom
    l_halt = loss_halt_sum / max(halt_w_sum, 1.0)
    total = alpha_rescue * l_rescue + alpha_dup * l_dup + alpha_halt * l_halt
    return {
        "loss": total,
        "l_rescue": float(l_rescue.detach().item()),
        "l_dup": float(l_dup.detach().item()),
        "l_halt": float(l_halt.detach().item()),
        "p_halt_mean": p_halt.mean(),
        "r1_acc": r1_hits / denom,
        "pr_rescued": pr_rescued,
        "r1_missed": miss_cnt,
    }


def _compute_sample_loss(
    mtp: TrainableQwen38MTP,
    sample: dict[str, Any],
    dev: torch.device,
    args: argparse.Namespace,
) -> dict[str, Any]:
    ids = sample["input_ids"].to(dev, dtype=torch.long).unsqueeze(0)  # [1, L]
    hs = sample["hidden_states"].to(dev, dtype=torch.bfloat16).unsqueeze(0)  # [1, L, H]
    t_ids = sample["teacher_top_ids"].to(dev, dtype=torch.long)  # [L, M]
    t_lps = sample["teacher_top_logprobs"].to(dev, dtype=torch.float16)  # [L, M]
    prompt_len = int(sample["prompt_len"])
    L = int(ids.shape[1])

    K = int(args.num_draft_steps)
    weights = [float(x) for x in args.step_weights]
    assert len(weights) == K

    pr_ver = int(getattr(args, "pr_version", 1))
    freeze_bb = (args.mode == "pr") and bool(getattr(args, "freeze_backbone", False))

    tot_loss = hs.new_zeros((), dtype=torch.float32)
    w_norm = 0.0
    p_halt_list: list[torch.Tensor] = []
    k0_r1_acc = 0.0
    k0_rescue_num = 0.0
    k0_miss_num = 0.0

    # Step 0 unroll inputs
    T0 = L - 1
    tok0 = ids[:, 1:L]
    pos0 = torch.arange(T0, device=dev, dtype=torch.long)
    if freeze_bb:
        with torch.no_grad():
            f_prev, kv0 = mtp.forward_one_pass(tok0, hs[:, :T0], pos0)
    else:
        f_prev, kv0 = mtp.forward_one_pass(tok0, hs[:, :T0], pos0)
    ancestor_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []

    for k in range(K):
        Tk = L - 1 - k
        if Tk <= prompt_len:
            break
        if k == 0:
            h_in_k = hs[:, :T0]
            f_cur = f_prev
            kv_prefix = kv0
            extra_kvs = None
        else:
            tok_k = ids[:, 1 + k : L]
            pos_k = torch.arange(k, k + Tk, device=dev, dtype=torch.long)
            kv_prefix = (kv0[0][:, :, :Tk], kv0[1][:, :, :Tk])
            extra_kvs = [(ak[0][:, :, :Tk], ak[1][:, :, :Tk]) for ak in ancestor_kvs]
            h_in_k = f_prev[:, :Tk]
            if freeze_bb:
                with torch.no_grad():
                    f_cur, kv_cur = mtp.forward_one_pass(
                        tok_k,
                        h_in_k,
                        pos_k,
                        prefix_kv=kv_prefix,
                        extra_self_kvs=extra_kvs,
                    )
            else:
                f_cur, kv_cur = mtp.forward_one_pass(
                    tok_k,
                    h_in_k,
                    pos_k,
                    prefix_kv=kv_prefix,
                    extra_self_kvs=extra_kvs,
                )
            ancestor_kvs.append(kv_cur)

        # Response-only loss mask: predict x_{prompt_len+1+k .. L} at indices [prompt_len-1 .. Tk-1]
        s_start = prompt_len - 1
        N_resp = Tk - s_start
        if N_resp <= 0:
            break

        # Target distributions at teacher index t + 1 + k for t in [s_start .. Tk-1]
        tid_resp = t_ids[s_start + 1 + k : L]  # [N_resp, M]
        tlp_resp = t_lps[s_start + 1 + k : L]  # [N_resp, M]
        f_r1_resp = f_cur[0, s_start:Tk]  # [N_resp, H]

        wk = weights[k]
        if args.mode == "control":
            kl_k, acc_k = _chunked_kl_control(
                f_r1_resp,
                mtp.lm_head_weight,
                tid_resp,
                tlp_resp,
                chunk_tokens=args.kl_chunk_tokens,
            )
            tot_loss = tot_loss + wk * kl_k
            w_norm += wk
            if k == 0:
                k0_r1_acc = acc_k
        else:
            f_det = f_cur.detach()
            h_in_det = h_in_k.detach()
            if pr_ver == 2:
                h_pr = mtp.apply_pr_self_query(h_in_det, f_det)
            else:
                h_pr = mtp.apply_pr_self_query(f_det)
            halt_logit = mtp.compute_pr_halt_logit(f_det)  # [1, Tk]
            pos_cur = torch.arange(k, k + Tk, device=dev, dtype=torch.long)
            tok_cur = ids[:, 1 + k : L]
            f_pr_raw, _ = mtp.forward_one_pass(
                tok_cur,
                h_pr,
                pos_cur,
                prefix_kv=kv_prefix,
                extra_self_kvs=extra_kvs,
            )
            f_pr = mtp.apply_pr_out_adapter(f_pr_raw)
            f_pr_resp = f_pr[0, s_start:Tk]
            hl_resp = halt_logit[0, s_start:Tk]

            if pr_ver == 2 or freeze_bb:
                pr_stats = _chunked_kl_pr_v2(
                    f_r1_resp.detach() if freeze_bb else f_r1_resp,
                    f_pr_resp,
                    hl_resp,
                    mtp.lm_head_weight,
                    tid_resp,
                    tlp_resp,
                    alpha_rescue=args.alpha_rescue,
                    alpha_dup=getattr(args, "alpha_dup", 0.25),
                    alpha_halt=args.alpha_halt,
                    halt_neg_weight=getattr(args, "halt_neg_weight", 5.0),
                    chunk_tokens=args.kl_chunk_tokens,
                )
            else:
                pr_stats = _chunked_kl_pr(
                    f_r1_resp,
                    f_pr_resp,
                    hl_resp,
                    mtp.lm_head_weight,
                    tid_resp,
                    tlp_resp,
                    alpha_r1=args.alpha_r1,
                    alpha_mix=args.alpha_mix,
                    alpha_rescue=args.alpha_rescue,
                    alpha_halt=args.alpha_halt,
                    chunk_tokens=args.kl_chunk_tokens,
                )
            tot_loss = tot_loss + wk * pr_stats["loss"]
            w_norm += wk
            if not bool(torch.isfinite(pr_stats["loss"]).all().item()):
                print(
                    f"[WARN non-finite sample loss] k={k} L={L} prompt_len={prompt_len}: "
                    f"l_rescue={pr_stats.get('l_rescue')} l_dup={pr_stats.get('l_dup')} "
                    f"l_halt={pr_stats.get('l_halt')}",
                    flush=True,
                )
            p_halt_list.append(pr_stats["p_halt_mean"])
            if k == 0:
                k0_r1_acc = pr_stats["r1_acc"]
                k0_rescue_num = pr_stats["pr_rescued"]
                k0_miss_num = pr_stats["r1_missed"]

        f_prev = f_cur

    distill_loss = tot_loss / max(w_norm, 1e-6)
    p_halt_mean = (
        torch.stack(p_halt_list).mean()
        if p_halt_list
        else hs.new_zeros((), dtype=torch.float32)
    )
    return {
        "loss": distill_loss,
        "p_halt_mean": p_halt_mean,
        "k0_r1_acc": k0_r1_acc,
        "k0_rescue_num": k0_rescue_num,
        "k0_miss_num": k0_miss_num,
    }


class _DDPWrapper(torch.nn.Module):
    def __init__(self, mtp: TrainableQwen38MTP) -> None:
        super().__init__()
        self.mtp = mtp

    def forward(self, sample: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
        return _compute_sample_loss(self.mtp, sample, self.mtp.lm_head_weight.device, args)


def _load_hot_map(path: Optional[pathlib.Path], dev: torch.device) -> Optional[torch.Tensor]:
    if path is None or not path.exists():
        return None
    t = torch.load(str(path), map_location="cpu", weights_only=False)
    return t.to(dev, dtype=torch.long)


def _extract_topk_probs_ids(
    logits_2d: torch.Tensor,
    topk: int,
    hot_ids: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if hot_ids is not None:
        sub_z = logits_2d.index_select(-1, hot_ids)
        p = torch.softmax(sub_z.float(), dim=-1)
        tp, ti = torch.topk(p, topk, dim=-1)
        return tp, hot_ids[ti]
    p = torch.softmax(logits_2d.float(), dim=-1)
    return torch.topk(p, topk, dim=-1)


def _simulate_from_topk(
    r1_tp: torch.Tensor,  # [N_pos, K, topk] float32
    r1_ti: torch.Tensor,  # [N_pos, K, topk] long/int
    all_gt_future: torch.Tensor,  # [N_pos, K] long
    *,
    K: int,
    topk: int,
    tree_budget: int,
    pr_tp: Optional[torch.Tensor] = None,  # [N_pos, K-1, topk]
    pr_ti: Optional[torch.Tensor] = None,  # [N_pos, K-1, topk]
    all_halt_p: Optional[torch.Tensor] = None,  # [N_pos, K-1]
    pr_score_scale: float = 1.0,
) -> dict[str, float]:
    """Exact vectorized simulation of SGLang's EAGLE greedy tree verify from pre-extracted topk."""
    N = r1_tp.shape[0]
    if N == 0:
        return {"gamma_tree": 1.0, "gamma_tree_expanded": 1.0, "pr_rescues": 0.0, "pr_rescues_exp": 0.0, "halt_hit_mean": 0.0, "halt_miss_mean": 0.0}

    dev = r1_tp.device
    gt = all_gt_future  # [N, K]
    r1_tp_list = [r1_tp[:, k, :] for k in range(K)]
    r1_ti_list = [r1_ti[:, k, :] for k in range(K)]

    has_pr = (pr_tp is not None) and (pr_ti is not None) and (all_halt_p is not None) and (pr_score_scale > 0.0)
    pr_tp_list = [pr_tp[:, k, :] for k in range(K - 1)] if has_pr else []
    pr_ti_list = [pr_ti[:, k, :] for k in range(K - 1)] if has_pr else []

    # Compare tree acceptance step by step along the true greedy path `[gt[0]..gt[K-1]]`:
    # For each depth k = 0..K-1, can gt[k] be selected into top-(M-1) given prefix [gt[0]..gt[k-1]] was selected?
    # Build candidate score pool per position N (all R1 step scores along active topk lanes + PR scores at parent depth k-1).
    # For conservative + realistic tree budget competition, include all K*(topk) scores + top-(k) sibling expansions
    # using standard exponential score decay `cum_score_k = cum_score_{k-1} * step_p`.
    # Specifically, along the ground-truth parent node:
    # - Cumulative path score of reaching true depth k via R1: P_true_prefix[k]
    # - For depth k node `gt[k]`:
    #   - If gt[k] in r1_ti[k], its R1 score is P_true_prefix[k-1] * r1_tp[k, match_idx]
    #   - Else if has_pr and gt[k] in pr_ti[k], its PR score is P_true_prefix[k-1] * (1 - halt_p[k]) * pr_score_scale * pr_tp[k, match_idx] * 0.999
    # Wait: what about OTHER competing candidates in the tree?
    # At depth 0: topk candidates (scores = r1_tp[0] + optional PR root candidates `(1-halt[0])*pr_score_scale*pr_tp[0]*0.999`).
    # At depth d >= 1: SGLang expands top-`topk` nodes from depth d-1, producing `topk*topk` R1 candidates plus `m=1` PR (`topk` candidates).
    # Approximate off-path branch token probs at depth d using the top-1/top-2 conditional prob magnitudes at nearby response positions,
    # Wait — even simpler: we want ZERO approximation bias, so let's evaluate BOTH:
    # 1) Exact Candidate Budget Model with full `topk + PR` tree score competition (top-1 parent gets R1 scores at step d;
    #    second parent gets `r1_p[d-1, 1] * r1_tp_avg_factor` estimated conservatively as `r1_tp[d-1, 1] * r1_tp[d]`,
    #    PLUS PR candidates at depth d-1!).
    # Wait: let's check for K=5, topk=2, M=16:
    # Look at the number of total R1 candidates when K=5, topk=2:
    # Depth 0: 2
    # Depth 1: 4
    # Depth 2: 4
    # Depth 3: 4
    # Depth 4: 4
    # Total R1 candidates = 2 + 4 + 4 + 4 + 4 = 18!! (Only 3 excess over M-1 = 15!)
    # And with PR (m=1, topk=2): 4 PR steps * 2 = +8 PR candidates -> Total = 26 candidates, top-15 selected!
    cand_scores: list[torch.Tensor] = []
    exp_cand_scores: list[torch.Tensor] = []
    # Depth 0: 2 R1 nodes (+ 2 PR root nodes)
    cand_scores.append(r1_tp_list[0])  # [N, 2]
    r1_prefix_scores = r1_tp_list[0]  # [N, 2] = current topk scores at depth 0
    exp_frontier_max = torch.full((N,), -1.0, device=dev, dtype=torch.float32)
    if has_pr:
        q_pr0 = ((1.0 - all_halt_p[:, 0:1]) * pr_score_scale).clamp(max=1.0) * 0.999
        pr_sc0 = q_pr0 * pr_tp_list[0]
        dup0 = (pr_ti_list[0].unsqueeze(-1) == r1_ti_list[0].unsqueeze(-2)).any(dim=-1)
        pr_sc0 = torch.where(dup0, torch.full_like(pr_sc0, -1.0), pr_sc0)
        cand_scores.append(pr_sc0)
        exp_frontier_max = pr_sc0.max(dim=-1).values  # [N]

    # Track exact score of true prefix through R1 AND via PR!
    alive_mask = torch.ones((N,), device=dev, dtype=torch.bool)
    true_parent_score = torch.ones((N,), device=dev, dtype=torch.float32)
    true_node_scores: list[torch.Tensor] = []
    used_pr_at_depth: list[torch.Tensor] = []

    for k in range(K):
        # Compute candidate scores at depth k >= 1 for top-k active lanes
        if k >= 1:
            parent0_sc = r1_prefix_scores[:, 0:1] * r1_tp_list[k]  # [N, 2]
            parent1_sc = r1_prefix_scores[:, 1:2] * r1_tp_list[k]  # [N, 2]
            step_r1 = torch.cat([parent0_sc, parent1_sc], dim=-1)  # [N, 4]
            cand_scores.append(step_r1)
            r1_prefix_scores = torch.topk(step_r1, topk, dim=-1).values

            if has_pr and k < K - 1:
                hp_k = all_halt_p[:, k]
                q_prk = (((1.0 - hp_k) * pr_score_scale).clamp(max=1.0) * 0.999).unsqueeze(-1)
                pr_sck = true_parent_score.unsqueeze(-1) * q_prk * pr_tp_list[k]  # [N, 2]
                dupk = (pr_ti_list[k].unsqueeze(-1) == r1_ti_list[k].unsqueeze(-2)).any(dim=-1)
                pr_sck = torch.where(dupk, torch.full_like(pr_sck, -1.0), pr_sck)
                cand_scores.append(pr_sck)

                # Expand lane (m_exp=1) continuation candidates competing for the SAME M-1 tree budget
                exp_valid = exp_frontier_max > 0.0
                exp_sck = exp_frontier_max.clamp_min(0.0).unsqueeze(-1) * r1_tp_list[k] * 0.999
                exp_sck = torch.where(exp_valid.unsqueeze(-1), exp_sck, torch.full_like(exp_sck, -1.0))
                exp_cand_scores.append(exp_sck)
                exp_frontier_max = torch.maximum(pr_sck.max(dim=-1).values, exp_sck.max(dim=-1).values)

        # Match gt[k] against R1 and PR at depth k
        m_r1 = r1_ti_list[k] == gt[:, k : k + 1]  # [N, 2]
        hit_r1 = m_r1.any(dim=-1)
        p_r1 = (r1_tp_list[k] * m_r1.float()).max(dim=-1).values
        sc_r1 = torch.where(hit_r1, true_parent_score * p_r1, torch.full((N,), -1.0, device=dev))

        if has_pr and k < K - 1:
            m_pr = pr_ti_list[k] == gt[:, k : k + 1]
            hit_pr = m_pr.any(dim=-1)
            p_pr = (pr_tp_list[k] * m_pr.float()).max(dim=-1).values
            q_pr = ((1.0 - all_halt_p[:, k]) * pr_score_scale).clamp(max=1.0) * 0.999
            sc_pr = torch.where(hit_pr, true_parent_score * q_pr * p_pr, torch.full((N,), -1.0, device=dev))
            best_sc = torch.maximum(sc_r1, sc_pr)
            pr_won = (~hit_r1) & hit_pr
        else:
            best_sc = sc_r1
            pr_won = torch.zeros((N,), device=dev, dtype=torch.bool)

        true_node_scores.append(best_sc)
        used_pr_at_depth.append(pr_won)
        true_parent_score = best_sc.clamp_min(0.0)

    all_cands = torch.cat(cand_scores, dim=-1)  # [N, C]
    k_budget = min(tree_budget - 1, all_cands.shape[-1])
    kth_vals = torch.topk(all_cands, k_budget, dim=-1).values[:, -1]  # [N]

    if exp_cand_scores:
        all_cands_exp = torch.cat(cand_scores + exp_cand_scores, dim=-1)
        k_budget_exp = min(tree_budget - 1, all_cands_exp.shape[-1])
        kth_vals_exp = torch.topk(all_cands_exp, k_budget_exp, dim=-1).values[:, -1]
    else:
        kth_vals_exp = kth_vals

    # Track Leaf-PR, optimistic Expanded-PR, AND honest Expanded-PR (accounting for M-1 budget pressure of Expand candidates).
    acc_steps_leaf = torch.zeros((N,), device=dev, dtype=torch.float32)
    still_leaf = torch.ones((N,), device=dev, dtype=torch.bool)
    pr_rescues_leaf = 0.0

    acc_steps_exp = torch.zeros((N,), device=dev, dtype=torch.float32)
    still_exp = torch.ones((N,), device=dev, dtype=torch.bool)
    pr_rescues_exp = 0.0

    acc_steps_exp_hon = torch.zeros((N,), device=dev, dtype=torch.float32)
    still_exp_hon = torch.ones((N,), device=dev, dtype=torch.bool)
    pr_rescues_exp_hon = 0.0

    for k in range(K):
        in_tree = (true_node_scores[k] > 0.0) & (true_node_scores[k] >= kth_vals - 1e-9)
        still_leaf = still_leaf & in_tree
        acc_steps_leaf = acc_steps_leaf + still_leaf.float()

        still_exp = still_exp & in_tree
        acc_steps_exp = acc_steps_exp + still_exp.float()

        in_tree_hon = (true_node_scores[k] > 0.0) & (true_node_scores[k] >= kth_vals_exp - 1e-9)
        still_exp_hon = still_exp_hon & in_tree_hon
        acc_steps_exp_hon = acc_steps_exp_hon + still_exp_hon.float()

        if has_pr and k < K - 1:
            rescued_here_leaf = still_leaf & used_pr_at_depth[k]
            pr_rescues_leaf += float(rescued_here_leaf.sum().item())
            still_leaf = still_leaf & (~used_pr_at_depth[k])

            pr_rescues_exp += float((still_exp & used_pr_at_depth[k]).sum().item())
            pr_rescues_exp_hon += float((still_exp_hon & used_pr_at_depth[k]).sum().item())

    out = {
        "gamma_tree": float((1.0 + acc_steps_leaf.mean()).item()),
        "gamma_tree_expanded": float((1.0 + acc_steps_exp.mean()).item()),
        "gamma_tree_expanded_honest": float((1.0 + acc_steps_exp_hon.mean()).item()),
        "pr_rescues": float(pr_rescues_leaf),
        "pr_rescues_exp": float(pr_rescues_exp),
        "pr_rescues_exp_honest": float(pr_rescues_exp_hon),
        "r1_k0_acc": float((r1_ti_list[0][:, 0] == gt[:, 0]).float().mean().item()),
        "r1_k0_top2": float((r1_ti_list[0] == gt[:, 0:1]).any(dim=-1).float().mean().item()),
    }
    if all_halt_p is not None:
        h0 = all_halt_p[:, 0]
        hit0 = r1_ti_list[0][:, 0] == gt[:, 0]
        out["halt_hit_mean"] = float(h0[hit0].mean().item()) if hit0.any() else 0.0
        out["halt_miss_mean"] = float(h0[~hit0].mean().item()) if (~hit0).any() else 0.0
    return out


@torch.no_grad()
def evaluate_validation(
    mtp: TrainableQwen38MTP,
    val_samples: list[dict[str, Any]],
    dev: torch.device,
    rank: int,
    world_size: int,
    args: argparse.Namespace,
    hot_32k: Optional[torch.Tensor],
    hot_64k: Optional[torch.Tensor],
) -> dict[str, Any]:
    mtp.eval()
    # val_samples are already sharded across ranks by _load_shards()
    my_samples = val_samples
    K = int(args.num_draft_steps)

    tot_loss = 0.0
    tot_n = 0
    vocab_map = {"248k": None, "64k": hot_64k, "32k": hot_32k}
    r1_tp_acc: dict[str, list[torch.Tensor]] = {v: [] for v in vocab_map}
    r1_ti_acc: dict[str, list[torch.Tensor]] = {v: [] for v in vocab_map}
    pr_tp_acc: dict[str, list[torch.Tensor]] = {v: [] for v in vocab_map}
    pr_ti_acc: dict[str, list[torch.Tensor]] = {v: [] for v in vocab_map}
    r1_rk34_64_acc: list[torch.Tensor] = []
    cont_stats = {
        "n_miss2_k0": 0,
        "cont_fr1_hit1": 0,
        "cont_fr1_hit2": 0,
        "cont_fpr_hit1": 0,
        "cont_fpr_hit2": 0,
        "n_rescued_k0": 0,
        "resc_cont_fr1_hit1": 0,
        "resc_cont_fr1_hit2": 0,
        "resc_cont_fpr_hit1": 0,
        "resc_cont_fpr_hit2": 0,
    }
    halt_list: list[torch.Tensor] = []
    gt_list: list[torch.Tensor] = []
    cats_list: list[str] = []
    pr_ver = int(getattr(args, "pr_version", 1))

    for sample in my_samples:
        ids = sample["input_ids"].to(dev, dtype=torch.long).unsqueeze(0)
        hs = sample["hidden_states"].to(dev, dtype=torch.bfloat16).unsqueeze(0)
        t_ids = sample["teacher_top_ids"].to(dev, dtype=torch.long)
        prompt_len = int(sample["prompt_len"])
        L = int(ids.shape[1])

        res = _compute_sample_loss(mtp, sample, dev, args)
        tot_loss += float(res["loss"].item())
        tot_n += 1

        # Valid response step index t in [prompt_len - 1, L - 1 - K] -> predicts x_{prompt_len+1+k .. L}
        ids_ext = torch.cat(
            [
                ids[0].cpu(),
                torch.tensor([int(sample.get("next_token_id", int(t_ids[-1, 0].item())))], dtype=torch.long),
            ]
        )  # [L + 1]
        s_start = prompt_len - 1
        T_klast = L - K
        n_pos = T_klast - s_start
        if n_pos <= 0:
            continue

        T0 = L - 1
        pos0 = torch.arange(T0, device=dev, dtype=torch.long)
        f_prev, kv0 = mtp.forward_one_pass(ids[:, 1:L], hs[:, :T0], pos0)
        ancestor_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []

        step_r1_tp: dict[str, list[torch.Tensor]] = {v: [] for v in vocab_map}
        step_r1_ti: dict[str, list[torch.Tensor]] = {v: [] for v in vocab_map}
        step_rk34_64: list[torch.Tensor] = []
        step_pr_tp: dict[str, list[torch.Tensor]] = {v: [] for v in vocab_map}
        step_pr_ti: dict[str, list[torch.Tensor]] = {v: [] for v in vocab_map}
        step_hp = []
        step_gt = []
        f_pr0_saved = None
        kv_pr0_saved = None
        for k in range(K):
            Tk = L - 1 - k
            if k == 0:
                h_in_k = hs[:, :T0]
                f_cur = f_prev
                kv_pref = kv0
                ext_kv = None
            else:
                h_in_k = f_prev[:, :Tk]
                f_cur, kv_cur = mtp.forward_one_pass(
                    ids[:, 1 + k : L],
                    h_in_k,
                    torch.arange(k, k + Tk, device=dev, dtype=torch.long),
                    prefix_kv=(kv0[0][:, :, :Tk], kv0[1][:, :, :Tk]),
                    extra_self_kvs=[(ak[0][:, :, :Tk], ak[1][:, :, :Tk]) for ak in ancestor_kvs],
                )
                kv_pref = (kv0[0][:, :, :Tk], kv0[1][:, :, :Tk])
                ext_kv = [(ak[0][:, :, :Tk], ak[1][:, :, :Tk]) for ak in ancestor_kvs]
                ancestor_kvs.append(kv_cur)

            f_slice = f_cur[0, s_start : s_start + n_pos]  # [n_pos, H]
            z_r1 = F.linear(f_slice.to(mtp.lm_head_weight.dtype), mtp.lm_head_weight)
            for v_name, v_tensor in vocab_map.items():
                if v_name == "64k":
                    tp4, ti4 = _extract_topk_probs_ids(z_r1, 4, v_tensor)
                    step_r1_tp[v_name].append(tp4[:, :2].cpu())
                    step_r1_ti[v_name].append(ti4[:, :2].cpu())
                    step_rk34_64.append(ti4[:, 2:4].cpu())
                else:
                    tp, ti = _extract_topk_probs_ids(z_r1, 2, v_tensor)
                    step_r1_tp[v_name].append(tp.cpu())
                    step_r1_ti[v_name].append(ti.cpu())
            del z_r1
            step_gt.append(ids_ext[s_start + 2 + k : s_start + 2 + k + n_pos])

            if args.mode == "pr" and k < K - 1:
                h_pr = mtp.apply_pr_self_query(h_in_k, f_cur) if pr_ver == 2 else mtp.apply_pr_self_query(f_cur)
                f_pr_raw, kv_pr_cur = mtp.forward_one_pass(
                    ids[:, 1 + k : L],
                    h_pr,
                    torch.arange(k, k + Tk, device=dev, dtype=torch.long),
                    prefix_kv=kv_pref,
                    extra_self_kvs=ext_kv,
                )
                f_pr = mtp.apply_pr_out_adapter(f_pr_raw)
                if k == 0:
                    f_pr0_saved = f_pr
                    kv_pr0_saved = kv_pr_cur
                hp = mtp.compute_pr_halt_prob(f_cur)[0, s_start : s_start + n_pos].cpu()
                z_pr = F.linear(
                    f_pr[0, s_start : s_start + n_pos].to(mtp.lm_head_weight.dtype),
                    mtp.lm_head_weight,
                )
                for v_name, v_tensor in vocab_map.items():
                    tp, ti = _extract_topk_probs_ids(z_pr, 2, v_tensor)
                    step_pr_tp[v_name].append(tp.cpu())
                    step_pr_ti[v_name].append(ti.cpu())
                del z_pr
                step_hp.append(hp)

            f_prev = f_cur

        # 2-hop continuation sanity check on k=0 R1-top2-missed positions (f_pr0 vs f_r1_0)
        if args.mode == "pr" and K >= 2 and f_pr0_saved is not None and kv_pr0_saved is not None:
            T1 = L - 2
            f_cont_fpr, _ = mtp.forward_one_pass(
                ids[:, 2:L],
                f_pr0_saved[:, :T1],
                torch.arange(1, 1 + T1, device=dev, dtype=torch.long),
                prefix_kv=(kv0[0][:, :, :T1], kv0[1][:, :, :T1]),
                extra_self_kvs=[(kv_pr0_saved[0][:, :, :T1], kv_pr0_saved[1][:, :, :T1])],
            )
            z_cf = F.linear(
                f_cont_fpr[0, s_start : s_start + n_pos].to(mtp.lm_head_weight.dtype),
                mtp.lm_head_weight,
            )
            _, c_ti_fpr = _extract_topk_probs_ids(z_cf, 2, hot_64k)
            c_ti_fpr = c_ti_fpr.cpu()
            del z_cf, f_cont_fpr

            g0 = step_gt[0].unsqueeze(-1)  # [n_pos, 1]
            g1 = step_gt[1].unsqueeze(-1)
            r1_ti0 = step_r1_ti["64k"][0]
            r1_ti1 = step_r1_ti["64k"][1]
            pr_ti0 = step_pr_ti["64k"][0]
            miss2_k0 = ~(r1_ti0 == g0).any(dim=-1)
            if miss2_k0.any():
                fr1_h1 = (r1_ti1[:, :1] == g1).any(dim=-1)
                fr1_h2 = (r1_ti1 == g1).any(dim=-1)
                fpr_h1 = (c_ti_fpr[:, :1] == g1).any(dim=-1)
                fpr_h2 = (c_ti_fpr == g1).any(dim=-1)
                cont_stats["n_miss2_k0"] += int(miss2_k0.sum().item())
                cont_stats["cont_fr1_hit1"] += int((miss2_k0 & fr1_h1).sum().item())
                cont_stats["cont_fr1_hit2"] += int((miss2_k0 & fr1_h2).sum().item())
                cont_stats["cont_fpr_hit1"] += int((miss2_k0 & fpr_h1).sum().item())
                cont_stats["cont_fpr_hit2"] += int((miss2_k0 & fpr_h2).sum().item())

                resc0 = miss2_k0 & (pr_ti0 == g0).any(dim=-1)
                if resc0.any():
                    cont_stats["n_rescued_k0"] += int(resc0.sum().item())
                    cont_stats["resc_cont_fr1_hit1"] += int((resc0 & fr1_h1).sum().item())
                    cont_stats["resc_cont_fr1_hit2"] += int((resc0 & fr1_h2).sum().item())
                    cont_stats["resc_cont_fpr_hit1"] += int((resc0 & fpr_h1).sum().item())
                    cont_stats["resc_cont_fpr_hit2"] += int((resc0 & fpr_h2).sum().item())

        for v_name in vocab_map:
            r1_tp_acc[v_name].append(torch.stack(step_r1_tp[v_name], dim=1))
            r1_ti_acc[v_name].append(torch.stack(step_r1_ti[v_name], dim=1))
            if args.mode == "pr":
                pr_tp_acc[v_name].append(torch.stack(step_pr_tp[v_name], dim=1))
                pr_ti_acc[v_name].append(torch.stack(step_pr_ti[v_name], dim=1))
        r1_rk34_64_acc.append(torch.stack(step_rk34_64, dim=1))
        gt_list.append(torch.stack(step_gt, dim=1))  # [n_pos, K]
        cats_list.extend([str(sample.get("category", "unknown"))] * n_pos)
        if args.mode == "pr":
            halt_list.append(torch.stack(step_hp, dim=1))  # [n_pos, K-1]

    # Pre-extracted top-2 tensors total ~8 MB across val_1k -> zero OOM.
    local_metrics: dict[str, Any] = {"tot_loss": tot_loss, "tot_n": tot_n, "cont_stats": cont_stats}
    if gt_list:
        gt_all = torch.cat(gt_list, dim=0).to(dev)
        hp_all = torch.cat(halt_list, dim=0).to(dev) if halt_list else None
        r1_tp_dev = {v: torch.cat(r1_tp_acc[v], dim=0).to(dev) for v in vocab_map}
        r1_ti_dev = {v: torch.cat(r1_ti_acc[v], dim=0).to(dev) for v in vocab_map}
        pr_tp_dev = {v: torch.cat(pr_tp_acc[v], dim=0).to(dev) for v in vocab_map} if halt_list else {}
        pr_ti_dev = {v: torch.cat(pr_ti_acc[v], dim=0).to(dev) for v in vocab_map} if halt_list else {}

        n_pos_tot = int(gt_all.shape[0])
        local_metrics["n_pos"] = n_pos_tot

        sim_results: dict[str, dict[str, float]] = {}
        for v_name in vocab_map:
            for budget in (16, 24):
                tag = f"{v_name}_M{budget}"
                s_res = _simulate_from_topk(
                    r1_tp_dev[v_name],
                    r1_ti_dev[v_name],
                    gt_all,
                    K=K,
                    topk=2,
                    tree_budget=budget,
                    pr_tp=pr_tp_dev.get(v_name),
                    pr_ti=pr_ti_dev.get(v_name),
                    all_halt_p=hp_all,
                    pr_score_scale=float(getattr(args, "pr_score_scale", 1.0)),
                )
                sim_results[tag] = s_res
        local_metrics["sim"] = sim_results

        if getattr(args, "sweep_pr_scales", False) and hp_all is not None:
            sweep: dict[str, dict[str, Any]] = {}
            for sc in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0):
                sc_k = str(sc)
                sweep[sc_k] = {}
                for v_name in ("64k", "32k"):
                    for b_val in (16, 24):
                        sweep[sc_k][f"{v_name}_M{b_val}"] = _simulate_from_topk(
                            r1_tp_dev[v_name],
                            r1_ti_dev[v_name],
                            gt_all,
                            K=K,
                            topk=2,
                            tree_budget=b_val,
                            pr_tp=pr_tp_dev.get(v_name),
                            pr_ti=pr_ti_dev.get(v_name),
                            all_halt_p=hp_all,
                            pr_score_scale=sc,
                        )
            local_metrics["pr_scale_sweep"] = sweep

        # Per-depth PR rescue diagnostics on 64K
        if args.mode == "pr" and "64k" in pr_ti_dev and r1_rk34_64_acc:
            rk34_dev = torch.cat(r1_rk34_64_acc, dim=0).to(dev)
            depth_diag: dict[str, dict[str, float]] = {}
            r1_ti64 = r1_ti_dev["64k"]
            pr_ti64 = pr_ti_dev["64k"]
            for kd in range(K - 1):
                gk = gt_all[:, kd : kd + 1]
                hit2 = (r1_ti64[:, kd] == gk).any(dim=-1)
                miss2 = ~hit2
                n_m2 = int(miss2.sum().item())
                hit_rk34 = (rk34_dev[:, kd] == gk).any(dim=-1)
                hit_pr2 = (pr_ti64[:, kd] == gk).any(dim=-1)
                pr_dup = (pr_ti64[:, kd].unsqueeze(-1) == r1_ti64[:, kd].unsqueeze(-2)).any(dim=-1).float().mean().item()
                hk = hp_all[:, kd]
                depth_diag[f"k{kd}"] = {
                    "n_miss2": float(n_m2),
                    "r1_t2": float(hit2.float().mean().item()),
                    "pr_t2_given_miss2_hits": float((miss2 & hit_pr2).sum().item()),
                    "rk34_given_miss2_hits": float((miss2 & hit_rk34).sum().item()),
                    "pr_novel_vs_rk34_hits": float((miss2 & hit_pr2 & (~hit_rk34)).sum().item()),
                    "pr_dup_r1t2_sum": float(pr_dup * n_pos_tot),
                    "halt_hit2_sum": float(hk[hit2].sum().item()) if hit2.any() else 0.0,
                    "halt_hit2_cnt": float(hit2.sum().item()),
                    "halt_miss2_sum": float(hk[miss2].sum().item()) if miss2.any() else 0.0,
                    "halt_miss2_cnt": float(miss2.sum().item()),
                }
            local_metrics["pr_depth_diag"] = depth_diag
            del rk34_dev

        cat_res: dict[str, dict[str, Any]] = {}
        for cat in sorted(set(cats_list)):
            idx_c = torch.tensor([i for i, c in enumerate(cats_list) if c == cat], device=dev, dtype=torch.long)
            cat_res[cat] = {"n_pos": int(idx_c.numel())}
            for v_name in ("64k", "32k"):
                c_sim = _simulate_from_topk(
                    r1_tp_dev[v_name][idx_c],
                    r1_ti_dev[v_name][idx_c],
                    gt_all[idx_c],
                    K=K,
                    topk=2,
                    tree_budget=16,
                    pr_tp=pr_tp_dev[v_name][idx_c] if v_name in pr_tp_dev else None,
                    pr_ti=pr_ti_dev[v_name][idx_c] if v_name in pr_ti_dev else None,
                    all_halt_p=hp_all[idx_c] if hp_all is not None else None,
                    pr_score_scale=float(getattr(args, "pr_score_scale", 1.0)),
                )
                cat_res[cat][f"{v_name}_M16"] = c_sim
        local_metrics["by_category"] = cat_res
        del gt_all, hp_all, r1_tp_dev, r1_ti_dev, pr_tp_dev, pr_ti_dev

    if world_size > 1 and dist.is_initialized():
        gathered: list[Optional[dict[str, Any]]] = [None] * world_size if rank == 0 else []
        dist.gather_object(local_metrics, gathered if rank == 0 else None, dst=0)
        if rank != 0:
            mtp.train()
            return {}
        items = [x for x in gathered if x is not None]
    else:
        items = [local_metrics]

    # Merge on rank 0
    g_loss = sum(x["tot_loss"] for x in items) / max(sum(x["tot_n"] for x in items), 1)
    g_pos = sum(x.get("n_pos", 0) for x in items)
    merged: dict[str, Any] = {
        "val_loss": round(g_loss, 4),
        "val_samples": sum(x["tot_n"] for x in items),
        "val_positions": g_pos,
        "sim": {},
        "by_category": {},
    }
    if g_pos > 0:
        first_sim = next((x["sim"] for x in items if "sim" in x), {})
        for tag in first_sim:
            agg: dict[str, float] = {}
            for k_m in first_sim[tag]:
                if k_m in ("pr_rescues", "pr_rescues_exp", "pr_rescues_exp_honest"):
                    agg[k_m] = round(sum(x["sim"][tag][k_m] for x in items if "sim" in x), 1)
                else:
                    agg[k_m] = round(
                        sum(x["sim"][tag][k_m] * x["n_pos"] for x in items if "sim" in x) / g_pos,
                        4,
                    )
            merged["sim"][tag] = agg

        first_sw = next((x["pr_scale_sweep"] for x in items if "pr_scale_sweep" in x), None)
        if first_sw:
            sw_out: dict[str, dict[str, Any]] = {}
            for sc_k, sc_dict in first_sw.items():
                sw_out[sc_k] = {}
                for tag in sc_dict:
                    sw_out[sc_k][tag] = {
                        k_m: (
                            round(sum(x["pr_scale_sweep"][sc_k][tag][k_m] for x in items if "pr_scale_sweep" in x), 1)
                            if k_m in ("pr_rescues", "pr_rescues_exp", "pr_rescues_exp_honest")
                            else round(sum(x["pr_scale_sweep"][sc_k][tag][k_m] * x["n_pos"] for x in items if "pr_scale_sweep" in x) / g_pos, 4)
                        )
                        for k_m in sc_dict[tag]
                    }
            merged["pr_scale_sweep"] = sw_out

        first_dd = next((x["pr_depth_diag"] for x in items if "pr_depth_diag" in x), None)
        if first_dd:
            dd_out: dict[str, dict[str, float]] = {}
            for kd in first_dd:
                nm2 = sum(x["pr_depth_diag"][kd]["n_miss2"] for x in items if "pr_depth_diag" in x)
                hh_cnt = sum(x["pr_depth_diag"][kd]["halt_hit2_cnt"] for x in items if "pr_depth_diag" in x)
                hm_cnt = sum(x["pr_depth_diag"][kd]["halt_miss2_cnt"] for x in items if "pr_depth_diag" in x)
                dd_out[kd] = {
                    "n_miss2": round(nm2, 0),
                    "r1_t2": round(sum(x["pr_depth_diag"][kd]["r1_t2"] * x["n_pos"] for x in items if "pr_depth_diag" in x) / g_pos, 4),
                    "P_pr_t2_given_miss2": round(sum(x["pr_depth_diag"][kd]["pr_t2_given_miss2_hits"] for x in items if "pr_depth_diag" in x) / max(nm2, 1.0), 4),
                    "P_rk34_given_miss2": round(sum(x["pr_depth_diag"][kd]["rk34_given_miss2_hits"] for x in items if "pr_depth_diag" in x) / max(nm2, 1.0), 4),
                    "P_pr_novel_vs_rk34": round(sum(x["pr_depth_diag"][kd]["pr_novel_vs_rk34_hits"] for x in items if "pr_depth_diag" in x) / max(nm2, 1.0), 4),
                    "PR_dup_r1t2": round(sum(x["pr_depth_diag"][kd]["pr_dup_r1t2_sum"] for x in items if "pr_depth_diag" in x) / g_pos, 4),
                    "halt_hit2": round(sum(x["pr_depth_diag"][kd]["halt_hit2_sum"] for x in items if "pr_depth_diag" in x) / max(hh_cnt, 1.0), 4),
                    "halt_miss2": round(sum(x["pr_depth_diag"][kd]["halt_miss2_sum"] for x in items if "pr_depth_diag" in x) / max(hm_cnt, 1.0), 4),
                }
            merged["pr_depth_diag"] = dd_out

        # Merge 2-hop continuation sanity check
        cs_tot = {k: sum(x.get("cont_stats", {}).get(k, 0) for x in items) for k in ("n_miss2_k0", "cont_fr1_hit1", "cont_fr1_hit2", "cont_fpr_hit1", "cont_fpr_hit2", "n_rescued_k0", "resc_cont_fr1_hit1", "resc_cont_fr1_hit2", "resc_cont_fpr_hit1", "resc_cont_fpr_hit2")}
        if cs_tot["n_miss2_k0"] > 0:
            nm0 = max(cs_tot["n_miss2_k0"], 1)
            nr0 = max(cs_tot["n_rescued_k0"], 1)
            merged["cont_2hop_k1"] = {
                "n_miss2_k0": cs_tot["n_miss2_k0"],
                "cont_k1_from_fr1_acc": round(cs_tot["cont_fr1_hit1"] / nm0, 4),
                "cont_k1_from_fr1_top2": round(cs_tot["cont_fr1_hit2"] / nm0, 4),
                "cont_k1_from_fpr_acc": round(cs_tot["cont_fpr_hit1"] / nm0, 4),
                "cont_k1_from_fpr_top2": round(cs_tot["cont_fpr_hit2"] / nm0, 4),
                "n_rescued_k0": cs_tot["n_rescued_k0"],
                "resc_cont_k1_from_fr1_acc": round(cs_tot["resc_cont_fr1_hit1"] / nr0, 4),
                "resc_cont_k1_from_fr1_top2": round(cs_tot["resc_cont_fr1_hit2"] / nr0, 4),
                "resc_cont_k1_from_fpr_acc": round(cs_tot["resc_cont_fpr_hit1"] / nr0, 4),
                "resc_cont_k1_from_fpr_top2": round(cs_tot["resc_cont_fpr_hit2"] / nr0, 4),
            }

        all_cats = sorted({c for x in items for c in x.get("by_category", {})})
        for cat in all_cats:
            c_tot = sum(x.get("by_category", {}).get(cat, {}).get("n_pos", 0) for x in items)
            if c_tot <= 0:
                continue
            merged["by_category"][cat] = {"n_pos": c_tot}
            for tag in ("64k_M16", "32k_M16"):
                c_g = sum(
                    x["by_category"][cat][tag]["gamma_tree"] * x["by_category"][cat]["n_pos"]
                    for x in items
                    if cat in x.get("by_category", {})
                ) / c_tot
                merged["by_category"][cat][tag] = {"gamma_tree": round(c_g, 4)}

    # Key scalar for early stopping / best ckpt
    merged["sim_gamma_64k_M16"] = merged["sim"].get("64k_M16", {}).get("gamma_tree", 1.0)
    merged["sim_gamma_32k_M16"] = merged["sim"].get("32k_M16", {}).get("gamma_tree", 1.0)
    merged["sim_gamma_248k_M16"] = merged["sim"].get("248k_M16", {}).get("gamma_tree", 1.0)
    mtp.train()
    return merged


def _train_worker(local_rank: int, world_size: int, args: argparse.Namespace) -> None:
    dev, backend = _select_device_and_backend(local_rank)
    is_dist = world_size > 1
    if is_dist:
        dist.init_process_group(backend=backend, rank=local_rank, world_size=world_size)

    rank = local_rank
    rng = random.Random(args.seed + rank * 9973)
    torch.manual_seed(args.seed + rank)

    if rank == 0:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[step2] Starting mode={args.mode} world={world_size} backend={backend} "
            f"out_dir={args.out_dir}",
            flush=True,
        )

    mtp = TrainableQwen38MTP.from_pretrained(
        args.model_dir,
        enable_pr=(args.mode == "pr"),
        pr_rank=args.pr_rank,
        halt_bias_init=args.halt_bias_init,
        pr_version=args.pr_version,
        init_ckpt=args.init_ckpt,
        dtype=torch.bfloat16,
    ).to(dev)
    if args.mode == "pr" and args.freeze_backbone:
        mtp.freeze_backbone()
    mtp.embed_tokens_weight = mtp.embed_tokens_weight.to(dev)
    mtp.lm_head_weight = mtp.lm_head_weight.to(dev)

    hot_32k = _load_hot_map(args.hot_32k, dev)
    hot_64k = _load_hot_map(args.hot_64k, dev)

    train_samples = _load_shards(
        args.train_shards, rank=rank, world_size=world_size, max_shards=args.max_train_shards
    )
    val_samples = (
        _load_shards([args.val_shards], rank=rank, world_size=world_size)
        if args.val_shards is not None
        else []
    )
    if rank == 0:
        print(
            f"[step2] Loaded train_samples(rank0)={len(train_samples)}, "
            f"val_samples(rank0)={len(val_samples)}",
            flush=True,
        )

    # Zero-shot / initial baseline eval at step=0
    best_gamma = -1.0
    best_val_loss = 1e9
    metrics_path = args.out_dir / "metrics.jsonl"
    best_ckpt_path = args.out_dir / "best_gamma_ckpt.safetensors"
    best_loss_ckpt_path = args.out_dir / "best_loss_ckpt.safetensors"

    if val_samples and not args.skip_eval0:
        v0 = evaluate_validation(mtp, val_samples, dev, rank, world_size, args, hot_32k, hot_64k)
        if rank == 0:
            rec = {"step": 0, **v0}
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[VAL step=0] {json.dumps(v0)}", flush=True)
            best_gamma = v0["sim_gamma_64k_M16"]
            best_val_loss = v0["val_loss"]

    if args.eval_only or args.max_steps <= 0:
        if is_dist:
            dist.barrier()
            dist.destroy_process_group()
        return

    # Parameter groups: base MTP weights vs PR new modules
    base_params: list[torch.nn.Parameter] = []
    base_no_wd: list[torch.nn.Parameter] = []
    new_params: list[torch.nn.Parameter] = []
    new_no_wd: list[torch.nn.Parameter] = []
    for name, p in mtp.named_parameters():
        p._param_name = name  # type: ignore[attr-defined]
        if not p.requires_grad:
            continue
        if name.startswith("pr_"):
            if p.ndim < 2 or "norm" in name or args.weight_decay <= 0:
                new_no_wd.append(p)
            else:
                new_params.append(p)
        elif p.ndim < 2 or "norm" in name or args.weight_decay <= 0:
            base_no_wd.append(p)
        else:
            base_params.append(p)

    opt_groups: list[dict[str, Any]] = []
    if base_params:
        opt_groups.append({"name": "base", "params": base_params, "lr": args.lr_base, "weight_decay": args.weight_decay})
    if base_no_wd:
        opt_groups.append({"name": "base", "params": base_no_wd, "lr": args.lr_base, "weight_decay": 0.0})
    if new_params:
        opt_groups.append({"name": "new", "params": new_params, "lr": args.lr_new, "weight_decay": args.weight_decay})
    if new_no_wd:
        opt_groups.append({"name": "new", "params": new_no_wd, "lr": args.lr_new, "weight_decay": 0.0})

    if rank == 0:
        n_train_p = sum(p.numel() for grp in opt_groups for p in grp["params"])
        print(
            f"[step2] Trainable params={n_train_p:,} (freeze_backbone={args.freeze_backbone}, pr_version={args.pr_version})",
            flush=True,
        )

    optimizer = _FP32MasterAdamW(opt_groups, betas=(0.9, 0.95))
    ddp_model = (
        DDP(_DDPWrapper(mtp), find_unused_parameters=False, broadcast_buffers=False)
        if is_dist
        else None
    )

    src_w_map = _parse_source_weights(args.source_weights)
    sample_weights = (
        [src_w_map.get(str(s.get("source", "unknown")), 1.0) for s in train_samples]
        if src_w_map
        else None
    )

    def _make_epoch_indices() -> list[int]:
        if sample_weights is None:
            idxs = list(range(len(train_samples)))
            rng.shuffle(idxs)
            return idxs
        idxs = rng.choices(range(len(train_samples)), weights=sample_weights, k=len(train_samples))
        rng.shuffle(idxs)
        return idxs

    epoch_idxs = _make_epoch_indices()
    cursor = 0

    def _next_sample() -> dict[str, Any]:
        nonlocal epoch_idxs, cursor
        if cursor >= len(epoch_idxs):
            epoch_idxs = _make_epoch_indices()
            cursor = 0
        s = train_samples[epoch_idxs[cursor]]
        cursor += 1
        return s

    no_improve_evals = 0
    nan_skips = 0
    mtp.train()

    for step in range(1, args.max_steps + 1):
        t0 = time.perf_counter()
        optimizer.set_group_lr("base", args.lr_base * _cosine_lr(step - 1, args.warmup_base, args.max_steps))
        if new_params or new_no_wd:
            optimizer.set_group_lr("new", args.lr_new * _cosine_lr(step - 1, args.warmup_new, args.max_steps))

        optimizer.zero_grad(set_to_none=True)
        step_loss_sum = 0.0
        step_reg_sum = 0.0
        step_phalt_sum = 0.0
        step_k0_acc_sum = 0.0

        for micro in range(args.grad_accum):
            sample = _next_sample()
            ctx = (
                ddp_model.no_sync()
                if (is_dist and micro < args.grad_accum - 1)
                else torch.enable_grad()
            )
            with ctx:
                if is_dist:
                    res = ddp_model(sample, args)
                else:
                    res = _compute_sample_loss(mtp, sample, dev, args)
                distill_loss = res["loss"]
                p_halt_mean = res["p_halt_mean"]

                reg_loss = distill_loss.new_zeros(())
                if args.mode == "pr" and args.beta > 0:
                    # Global differentiable batch mean marginal Halt probability for anti-collapse entropy
                    local_ph = p_halt_mean.reshape(1)
                    if is_dist:
                        g_ph = local_ph.detach().clone()
                        dist.all_reduce(g_ph, op=dist.ReduceOp.AVG)
                        q1_bar = ((local_ph + (world_size * g_ph - local_ph.detach())) / float(world_size)).clamp(1e-5, 1.0 - 1e-5)
                    else:
                        q1_bar = local_ph.clamp(1e-5, 1.0 - 1e-5)
                    q2_bar = (1.0 - q1_bar).clamp(1e-5, 1.0 - 1e-5)
                    ent = -(q1_bar * torch.log(q1_bar) + q2_bar * torch.log(q2_bar)).squeeze()
                    reg_loss = -float(args.beta) * ent

                tot = (distill_loss + reg_loss) / float(args.grad_accum)
                tot.backward()
                step_loss_sum += float(distill_loss.detach().item()) / float(args.grad_accum)
                step_reg_sum += float(reg_loss.detach().item()) / float(args.grad_accum)
                step_phalt_sum += float(p_halt_mean.detach().item()) / float(args.grad_accum)
                step_k0_acc_sum += float(res["k0_r1_acc"]) / float(args.grad_accum)

        if args.mode == "pr" and args.halt_gate_warmup_steps > 0 and step <= args.halt_gate_warmup_steps:
            for p_h in (mtp.pr_halt_norm.weight, mtp.pr_halt_proj.weight, mtp.pr_halt_proj.bias):
                p_h.grad = None

        gn, grad_skipped = optimizer.check_and_step(
            args.grad_clip,
            dev=dev,
            is_dist=is_dist,
            step=step,
            loss_val=step_loss_sum,
        )
        _sync_dev(dev)
        if grad_skipped:
            nan_skips += 1
            if nan_skips >= 10:
                raise RuntimeError(f"Aborting: nan_skips={nan_skips} reached limit at step={step}")
        gn_log = gn if math.isfinite(gn) else -1.0

        stat_t = torch.tensor(
            [step_loss_sum, step_reg_sum, step_phalt_sum, step_k0_acc_sum],
            device=dev,
            dtype=torch.float32,
        )
        if is_dist:
            dist.all_reduce(stat_t, op=dist.ReduceOp.AVG)

        if rank == 0 and (step % args.log_every == 0 or step == 1 or step == args.max_steps):
            dt = time.perf_counter() - t0
            row = {
                "step": step,
                "loss": round(float(stat_t[0].item()), 4),
                "reg": round(float(stat_t[1].item()), 5),
                "p_halt": round(float(stat_t[2].item()), 4),
                "k0_r1_acc": round(float(stat_t[3].item()), 4),
                "gnorm": round(gn_log, 3),
                "lr_base": round(optimizer.get_group_lr("base"), 8),
                "lr_new": round(optimizer.get_group_lr("new"), 7),
                "step_s": round(dt, 2),
                "mem_gb": round(_max_mem_gb(dev), 2),
            }
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(
                f"[{args.mode} step={step}/{args.max_steps}] loss={row['loss']:.4f} "
                f"p_halt={row['p_halt']:.3f} k0_acc={row['k0_r1_acc']:.3f} "
                f"gn={row['gnorm']:.2f} mem={row['mem_gb']}GB ({dt:.2f}s)",
                flush=True,
            )

        if val_samples and (step % args.eval_every == 0 or step == args.max_steps):
            vstat = evaluate_validation(mtp, val_samples, dev, rank, world_size, args, hot_32k, hot_64k)
            should_stop = 0
            if rank == 0:
                rec = {"step": step, **vstat}
                with metrics_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"[VAL {args.mode} step={step}] {json.dumps(vstat)}", flush=True)

                state_to_save: Optional[dict[str, torch.Tensor]] = None
                if vstat["val_loss"] <= best_val_loss:
                    best_val_loss = vstat["val_loss"]
                    state_to_save = {
                        **mtp.export_mtp_bf16_state_dict(),
                        **mtp.export_pr_state_dict(),
                    }
                    save_file(state_to_save, str(best_loss_ckpt_path))

                cur_g = float(vstat["sim_gamma_64k_M16"])
                if cur_g > best_gamma + 1e-4:
                    no_improve_evals = 0
                else:
                    no_improve_evals += 1
                if cur_g >= best_gamma:
                    best_gamma = cur_g
                    if state_to_save is None:
                        state_to_save = {
                            **mtp.export_mtp_bf16_state_dict(),
                            **mtp.export_pr_state_dict(),
                        }
                    save_file(state_to_save, str(best_ckpt_path))
                    meta = {
                        "mode": args.mode,
                        "best_step": step,
                        "best_sim_gamma_64k_M16": best_gamma,
                        "val_metrics": vstat,
                        "args": {k: str(v) if isinstance(v, pathlib.Path) else v for k, v in vars(args).items()},
                    }
                    (args.out_dir / "train_meta.json").write_text(
                        json.dumps(meta, indent=2, default=str) + "\n", encoding="utf-8"
                    )
                    print(
                        f"  -> Saved best_gamma_ckpt (sim_gamma_64k_M16={best_gamma:.4f}) to {best_ckpt_path}",
                        flush=True,
                    )

                if args.early_stop_patience > 0 and no_improve_evals >= args.early_stop_patience:
                    should_stop = 1
                    print(f"[EARLY_STOP step={step}] best_gamma={best_gamma:.4f}", flush=True)

            if is_dist and args.early_stop_patience > 0:
                st = torch.tensor([should_stop], device=dev, dtype=torch.int32)
                dist.broadcast(st, src=0)
                should_stop = int(st.item())
            if should_stop:
                break

    if rank == 0 and not best_ckpt_path.exists():
        state_to_save = {**mtp.export_mtp_bf16_state_dict(), **mtp.export_pr_state_dict()}
        save_file(state_to_save, str(best_ckpt_path))

    if is_dist:
        dist.barrier()
        dist.destroy_process_group()


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["control", "pr"], required=True)
    ap.add_argument("--model-dir", type=pathlib.Path, default=MODEL_DIR_DEFAULT)
    ap.add_argument("--init-ckpt", type=pathlib.Path, default=None)
    ap.add_argument("--train-shards", nargs="+", type=pathlib.Path, required=True)
    ap.add_argument("--val-shards", type=pathlib.Path, default=None)
    ap.add_argument("--hot-32k", type=pathlib.Path, default=pathlib.Path("/h/qwen38_27b_pr/token_maps/qwen38_27b_hot_32k.pt"))
    ap.add_argument("--hot-64k", type=pathlib.Path, default=pathlib.Path("/h/qwen38_27b_pr/token_maps/qwen38_27b_hot_64k.pt"))
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)

    ap.add_argument("--pr-rank", type=int, default=640)
    ap.add_argument("--pr-version", type=int, choices=[1, 2], default=2)
    ap.add_argument("--freeze-backbone", action="store_true")
    ap.add_argument("--halt-bias-init", type=float, default=2.0)

    ap.add_argument("--num-draft-steps", type=int, default=5)
    ap.add_argument("--step-weights", nargs="+", type=float, default=[1.0, 0.8, 0.65, 0.5, 0.4])
    ap.add_argument("--alpha-r1", type=float, default=0.6)
    ap.add_argument("--alpha-mix", type=float, default=0.4)
    ap.add_argument("--alpha-rescue", type=float, default=0.35)
    ap.add_argument("--alpha-dup", type=float, default=0.25)
    ap.add_argument("--alpha-halt", type=float, default=0.1)
    ap.add_argument("--halt-neg-weight", type=float, default=5.0)
    ap.add_argument("--beta", type=float, default=0.01)
    ap.add_argument("--halt-gate-warmup-steps", type=int, default=50)
    ap.add_argument("--kl-chunk-tokens", type=int, default=128)
    ap.add_argument("--pr-score-scale", type=float, default=1.0)
    ap.add_argument("--sweep-pr-scales", action="store_true")

    ap.add_argument("--max-steps", type=int, default=2065)
    ap.add_argument("--max-train-shards", type=int, default=0)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr-base", type=float, default=5e-5)
    ap.add_argument("--lr-new", type=float, default=5e-4)
    ap.add_argument("--warmup-base", type=int, default=100)
    ap.add_argument("--warmup-new", type=int, default=60)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--source-weights", type=str, default=None)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=688)
    ap.add_argument("--early-stop-patience", type=int, default=0)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--skip-eval0", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    _train_worker(local_rank, world_size, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
