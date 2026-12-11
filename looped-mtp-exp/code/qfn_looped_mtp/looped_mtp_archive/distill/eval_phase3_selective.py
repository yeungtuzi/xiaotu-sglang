#!/usr/bin/env python3
"""Offline Phase 3 selective-loop & dynamic early-exit audit on val_1k (995 samples).

Reuses TrainableQwen4ExpMTP and exact student greedy rollout semantics from Step 2
with multi-GPU Rank-0 single-read broadcast across 8 x MTT S5000, balanced sample
sharding across all 8 ranks, and k=0 (r=0) prefix sharing across no-extend policies.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
from typing import Any, Optional

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

DISTILL_DIR = pathlib.Path(__file__).resolve().parent
if str(DISTILL_DIR) not in sys.path:
    sys.path.insert(0, str(DISTILL_DIR))

from model_trainable_mtp import TrainableMTPLoopConfig, TrainableQwen4ExpMTP
from step2_train_looped_mtp_ddp import (
    _load_shards,
    _select_device_and_backend,
    _sim_gamma_from_acc,
)


def _policies() -> list[dict[str, Any]]:
    # Step mapping: k_idx=0 -> draft_extend, k_idx=1..5 -> draft_forward steps 0..4
    items: list[dict[str, Any]] = [
        {"name": "all", "kind": "static", "active_k": [0, 1, 2, 3, 4, 5]},
        {"name": "r0_only", "kind": "static", "active_k": []},
        {"name": "no_extend", "kind": "static", "active_k": [1, 2, 3, 4, 5]},
        {"name": "k1", "kind": "static", "active_k": [1]},
        {"name": "k12", "kind": "static", "active_k": [1, 2]},
        {"name": "k123", "kind": "static", "active_k": [1, 2, 3]},
        {"name": "k23", "kind": "static", "active_k": [2, 3]},
        {"name": "k2345", "kind": "static", "active_k": [2, 3, 4, 5]},
        {"name": "k345", "kind": "static", "active_k": [3, 4, 5]},
    ]
    for tau in (0.35, 0.45, 0.50, 0.55):
        items.append(
            {
                "name": f"gate_noext_t{int(round(tau * 100)):02d}",
                "kind": "gate",
                "active_k": [1, 2, 3, 4, 5],
                "tau": tau,
            }
        )
    for p_tau in (0.75, 0.85, 0.92):
        items.append(
            {
                "name": f"conf_noext_p{int(round(p_tau * 100)):02d}",
                "kind": "conf",
                "active_k": [1, 2, 3, 4, 5],
                "tau": p_tau,
            }
        )
    return items


def _load_balanced_val_samples(val_shards: pathlib.Path, rank: int, world_size: int) -> list[dict[str, Any]]:
    """Pair extractor-rank shard groups (r0..r3 -> 2 GPUs each) for even ~124 sample/GPU load."""
    if world_size == 8:
        pair_id = rank // 2
        half_idx = rank % 2
        pair_files = sorted(val_shards.glob(f"shard_r{pair_id}_*.pt"))
        if pair_files:
            pair_samples: list[dict[str, Any]] = []
            for sp in pair_files:
                payload = torch.load(str(sp), map_location="cpu")
                pair_samples.extend(payload["samples"])
            return pair_samples[half_idx::2]
    all_s = _load_shards(val_shards, rank=0, world_size=1)
    return all_s[rank::world_size]


@torch.no_grad()
def _run_step(
    model: TrainableQwen4ExpMTP,
    sample_t_ids: torch.Tensor,
    pos_base: torch.Tensor,
    L: int,
    sup_start: int,
    k_idx: int,
    cur_token_ids: torch.Tensor,
    hc_cur: torch.Tensor,
    past_kv_step1: Optional[tuple[torch.Tensor, torch.Tensor]],
    chain_kv_list: list[tuple[torch.Tensor, torch.Tensor]],
    need_r1_layer: bool,
    kind: str,
    tau: float,
    chunk_tokens: int,
) -> dict[str, Any]:
    lm_head_w = model.lm_head_weight
    layer = model.layers[0]
    dev = cur_token_ids.device
    T1 = L - 1

    embeds = model.embed_tokens(cur_token_ids)
    hc_in0 = model.fuse_inputs(embeds, hc_cur)
    # Match model_trainable_mtp.forward_one_draft_step: r=1 reads the SAME past_kv_step1 & chain_kv_list
    # BEFORE cur_kv is saved into past_kv_step1 / chain_kv_list!
    hc_0, cur_kv = layer(
        hc_in0,
        pos_base + k_idx,
        past_kv_step1=past_kv_step1,
        chain_kv_list=chain_kv_list if k_idx > 0 else None,
    )
    f_0, _ = model.hyper_connection_mixer.mix(hc_0)

    trig_mask: Optional[torch.Tensor] = None
    pred_ids_r0: Optional[torch.Tensor] = None

    if need_r1_layer and kind == "gate":
        lam0 = torch.sigmoid(model.mtp_halt_gate.proj(f_0)[..., 0].float())
        q1 = 1.0 - lam0
        trig_mask = q1 >= tau
    elif need_r1_layer and kind == "conf":
        pred_ids_r0 = torch.empty((T1,), dtype=torch.long, device=dev)
        pmax_buf = torch.empty((T1,), dtype=torch.float32, device=dev)
        for s in range(0, T1, chunk_tokens):
            e = min(s + chunk_tokens, T1)
            logits0 = F.linear(f_0[0, s:e].to(lm_head_w.dtype), lm_head_w)
            top1_v, top1_i = logits0.max(dim=-1)
            lse = torch.logsumexp(logits0.float(), dim=-1)
            pmax_buf[s:e] = torch.exp(top1_v.float() - lse)
            pred_ids_r0[s:e] = top1_i
        trig_mask = (pmax_buf < tau).unsqueeze(0)

    if not need_r1_layer:
        hc_step = hc_0
        f_step = f_0
        step_trig = 0.0
    else:
        q_vec = model.mtp_self_query(f_0) if model.mtp_self_query is not None else None
        h_in = model.fuse_inputs(q_vec, hc_0) if q_vec is not None else hc_0
        hc_1, _ = layer(
            h_in,
            pos_base + k_idx,
            past_kv_step1=past_kv_step1,
            chain_kv_list=chain_kv_list if k_idx > 0 else None,
        )
        f_1, _ = model.hyper_connection_mixer.mix(hc_1)
        q_w = model.mtp_halt_gate.compute_weights([f_0, f_1])
        w0_hc = q_w[..., 0:1].to(hc_0.dtype)
        w1_hc = q_w[..., 1:2].to(hc_1.dtype)
        w0_f = q_w[..., 0:1].to(f_0.dtype)
        w1_f = q_w[..., 1:2].to(f_1.dtype)
        hc_mix = w0_hc * hc_0 + w1_hc * hc_1
        f_mix = w0_f * f_0 + w1_f * f_1

        if trig_mask is not None:
            m_uns = trig_mask.unsqueeze(-1)
            hc_step = torch.where(m_uns, hc_mix, hc_0)
            f_step = torch.where(m_uns, f_mix, f_0)
            end_t_tmp = L - 1 - k_idx
            step_trig = (
                float(trig_mask[0, sup_start:end_t_tmp].float().sum().item())
                if end_t_tmp > sup_start
                else 0.0
            )
        else:
            hc_step = hc_mix
            f_step = f_mix
            step_trig = float(max(0, L - 1 - k_idx - sup_start))

    if pred_ids_r0 is not None and not need_r1_layer:
        pred_ids = pred_ids_r0
    else:
        pred_ids = torch.empty((T1,), dtype=torch.long, device=dev)
        for s in range(0, T1, chunk_tokens):
            e = min(s + chunk_tokens, T1)
            pred_ids[s:e] = F.linear(f_step[0, s:e].to(lm_head_w.dtype), lm_head_w).argmax(dim=-1)

    end_t = L - 1 - k_idx
    n_sup = 0.0
    hits = 0.0
    if end_t > sup_start:
        n_sup = float(end_t - sup_start)
        gt = sample_t_ids[sup_start + 1 + k_idx : end_t + 1 + k_idx, 0].clamp_min(0)
        hits = float((pred_ids[sup_start:end_t] == gt).sum().item())

    return {
        "hc_step": hc_step,
        "cur_kv": cur_kv,
        "pred_ids": pred_ids,
        "n_sup": n_sup,
        "hits": hits,
        "step_trig": step_trig,
    }


@torch.no_grad()
def _eval_one_sample(
    model: TrainableQwen4ExpMTP,
    sample: dict[str, Any],
    dev: torch.device,
    policy: dict[str, Any],
    *,
    num_draft_steps: int = 6,
    chunk_tokens: int = 256,
    cached_k0: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    lm_head_w = model.lm_head_weight
    ids = sample["input_ids"].long().to(dev)
    hc = sample["hc_hidden_states"].to(lm_head_w.dtype).to(dev)
    t_ids = sample["teacher_top_ids"].long().to(dev)
    prompt_len = int(sample["prompt_len"])
    L = int(ids.shape[0])
    if L < num_draft_steps + 3:
        raise ValueError("too short")

    T1 = L - 1
    pos_base = torch.arange(0, T1, device=dev, dtype=torch.long).unsqueeze(0)
    sup_start = max(0, prompt_len - 2)
    hc_cur = hc[:-1].unsqueeze(0)
    past_kv_step1 = None
    chain_kv_list: list[tuple[torch.Tensor, torch.Tensor]] = []
    cur_token_ids = ids[1:].unsqueeze(0)

    active_k = set(policy["active_k"])
    kind = policy["kind"]
    tau = float(policy.get("tau", 0.0))

    sup_counts = [0.0] * num_draft_steps
    hit_counts = [0.0] * num_draft_steps
    trig_num = 0.0
    trig_den = 0.0

    for k_idx in range(num_draft_steps):
        need_r1_layer = k_idx in active_k
        if k_idx == 0 and (not need_r1_layer) and cached_k0 is not None:
            st = cached_k0
        else:
            st = _run_step(
                model,
                t_ids,
                pos_base,
                L,
                sup_start,
                k_idx,
                cur_token_ids,
                hc_cur,
                past_kv_step1,
                chain_kv_list,
                need_r1_layer,
                kind,
                tau,
                chunk_tokens,
            )

        if k_idx == 0:
            past_kv_step1 = st["cur_kv"]
        else:
            chain_kv_list.append(st["cur_kv"])

        n_sup = st["n_sup"]
        if n_sup > 0.0:
            sup_counts[k_idx] = n_sup
            hit_counts[k_idx] = st["hits"]
            if kind in ("gate", "conf"):
                if need_r1_layer:
                    trig_num += st["step_trig"]
                    trig_den += n_sup
            else:
                trig_num += n_sup if need_r1_layer else 0.0
                trig_den += n_sup

        if k_idx + 1 < num_draft_steps:
            hc_cur = st["hc_step"]
            cur_token_ids = st["pred_ids"].unsqueeze(0)

    return {
        "sup": sup_counts,
        "hits": hit_counts,
        "trig_num": trig_num,
        "trig_den": trig_den,
    }


def _reduce_and_log(
    rank: int,
    world_size: int,
    dev: torch.device,
    pol: dict[str, Any],
    n_eval: int,
    t_num: float,
    t_den: float,
    sup: list[float],
    hits: list[float],
    elapsed_s: float,
) -> dict[str, Any]:
    vec = torch.tensor([float(n_eval), t_num, t_den] + sup + hits, dtype=torch.float64, device=dev)
    if world_size > 1:
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)
    v = vec.tolist()
    g_n = int(round(v[0]))
    g_tnum, g_tden = v[1], v[2]
    g_sup = v[3:9]
    g_hits = v[9:15]
    acc = [round(g_hits[k] / max(g_sup[k], 1.0), 4) for k in range(6)]
    gamma = _sim_gamma_from_acc(acc)
    p_trig = g_tnum / max(g_tden, 1.0)
    row = {
        "name": pol["name"],
        "kind": pol["kind"],
        "active_k": pol["active_k"],
        "threshold": pol.get("tau"),
        "n_samples": g_n,
        "acc": acc,
        "sim_gamma": gamma,
        "per_tok_trig_rate": round(p_trig, 4),
        "batch_trig_bs1": round(1.0 - (1.0 - p_trig) ** 1, 4),
        "batch_trig_bs4": round(1.0 - (1.0 - p_trig) ** 4, 4),
        "batch_trig_bs8": round(1.0 - (1.0 - p_trig) ** 8, 4),
        "elapsed_s": round(elapsed_s, 2),
    }
    if rank == 0:
        print(
            f"  [{row['name']:<16}] sim_gamma={row['sim_gamma']:.4f} acc={row['acc']} "
            f"trig={row['per_tok_trig_rate']:.4f} (bs4={row['batch_trig_bs4']:.4f}, bs8={row['batch_trig_bs8']:.4f}) ({row['elapsed_s']}s)",
            flush=True,
        )
    return row


def _worker(rank: int, world_size: int, args: argparse.Namespace) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(args.master_port)
    dev, backend = _select_device_and_backend(rank)
    if world_size > 1:
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)

    loop_cfg = TrainableMTPLoopConfig(
        steps=2,
        mode="full",
        gate_type="dynamic_sb",
        use_self_query=True,
        self_query_rank=640,
        mix_mode="hidden",
        halt_bias_init=1.5,
    )
    if world_size > 1:
        if rank == 0:
            model = TrainableQwen4ExpMTP.from_pretrained(
                args.orig_mtp_dir,
                args.target_model_dir,
                loop_cfg,
                init_ckpt=args.ckpt,
            )
        else:
            model = TrainableQwen4ExpMTP.from_config_only(
                args.orig_mtp_dir,
                loop_cfg,
            )
        model = model.to(dev)
        with torch.no_grad():
            for p in model.parameters():
                dist.broadcast(p.data, src=0)
            for b in model.buffers():
                dist.broadcast(b.data, src=0)
        dist.barrier()
    else:
        model = TrainableQwen4ExpMTP.from_pretrained(
            args.orig_mtp_dir,
            args.target_model_dir,
            loop_cfg,
            init_ckpt=args.ckpt,
        ).to(dev)
    model.eval()

    val_samples = _load_balanced_val_samples(args.val_shards, rank, world_size)
    policies = _policies()
    all_pol = policies[0]
    rest_pols = policies[1:]

    results = []
    t_all0 = time.time()

    # 1. Run `all` policy separately (also sanity-verifies exact match with Step 2 Step=2750)
    t0 = time.time()
    sup = [0.0] * 6
    hits = [0.0] * 6
    t_num = 0.0
    t_den = 0.0
    n_eval = 0
    for s in val_samples:
        try:
            r = _eval_one_sample(model, s, dev, all_pol, num_draft_steps=6, chunk_tokens=args.chunk_tokens)
        except ValueError:
            continue
        n_eval += 1
        for k in range(6):
            sup[k] += r["sup"][k]
            hits[k] += r["hits"][k]
        t_num += r["trig_num"]
        t_den += r["trig_den"]
    results.append(_reduce_and_log(rank, world_size, dev, all_pol, n_eval, t_num, t_den, sup, hits, time.time() - t0))

    # 2. Precompute k=0 (r=0) on CPU/GPU once per sample and reuse across all 15 non-extend policies
    t_rest0 = time.time()
    agg = {
        p["name"]: {"n_eval": 0, "t_num": 0.0, "t_den": 0.0, "sup": [0.0] * 6, "hits": [0.0] * 6}
        for p in rest_pols
    }
    for s in val_samples:
        L = int(s["input_ids"].shape[0])
        if L < 9:
            continue
        ids = s["input_ids"].long().to(dev)
        hc = s["hc_hidden_states"].to(model.lm_head_weight.dtype).to(dev)
        t_ids = s["teacher_top_ids"].long().to(dev)
        prompt_len = int(s["prompt_len"])
        T1 = L - 1
        pos_base = torch.arange(0, T1, device=dev, dtype=torch.long).unsqueeze(0)
        sup_start = max(0, prompt_len - 2)
        with torch.no_grad():
            st0 = _run_step(
                model,
                t_ids,
                pos_base,
                L,
                sup_start,
                0,
                ids[1:].unsqueeze(0),
                hc[:-1].unsqueeze(0),
                None,
                [],
                False,
                "static",
                0.0,
                args.chunk_tokens,
            )
            for pol in rest_pols:
                r = _eval_one_sample(
                    model,
                    s,
                    dev,
                    pol,
                    num_draft_steps=6,
                    chunk_tokens=args.chunk_tokens,
                    cached_k0=st0,
                )
                d = agg[pol["name"]]
                d["n_eval"] += 1
                for k in range(6):
                    d["sup"][k] += r["sup"][k]
                    d["hits"][k] += r["hits"][k]
                d["t_num"] += r["trig_num"]
                d["t_den"] += r["trig_den"]

    per_pol_s = (time.time() - t_rest0) / max(len(rest_pols), 1)
    for pol in rest_pols:
        d = agg[pol["name"]]
        results.append(
            _reduce_and_log(
                rank,
                world_size,
                dev,
                pol,
                d["n_eval"],
                d["t_num"],
                d["t_den"],
                d["sup"],
                d["hits"],
                per_pol_s,
            )
        )

    if rank == 0:
        r0_gamma = next(r["sim_gamma"] for r in results if r["name"] == "r0_only")
        all_gamma = next(r["sim_gamma"] for r in results if r["name"] == "all")
        for r in results:
            r["delta_vs_r0"] = round(r["sim_gamma"] - r0_gamma, 4)
            r["delta_vs_all"] = round(r["sim_gamma"] - all_gamma, 4)
        out_payload = {
            "ckpt": str(args.ckpt),
            "val_shards": str(args.val_shards),
            "total_elapsed_s": round(time.time() - t_all0, 2),
            "r0_gamma": r0_gamma,
            "all_gamma": all_gamma,
            "rows": results,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
        print(f"[eval_phase3_selective] Saved {len(results)} policies to {args.out} in {out_payload['total_elapsed_s']}s", flush=True)

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ckpt",
        type=pathlib.Path,
        default=pathlib.Path("/d/looped_mtp_pool50k/ckpts/pool50k_full_hidden/best_gamma_mtp.safetensors"),
    )
    ap.add_argument(
        "--orig-mtp-dir",
        type=pathlib.Path,
        default=pathlib.Path("/h/looped_mtp/qfn_mtp_bf16"),
    )
    ap.add_argument(
        "--target-model-dir",
        type=pathlib.Path,
        default=pathlib.Path("/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4"),
    )
    ap.add_argument(
        "--val-shards",
        type=pathlib.Path,
        default=pathlib.Path("/d/looped_mtp_pool50k/shards/val_1k"),
    )
    ap.add_argument(
        "--out",
        type=pathlib.Path,
        default=pathlib.Path("/d/looped_mtp_pool50k/logs/phase3_val1k_selective_audit.json"),
    )
    ap.add_argument("--nproc", type=int, default=8)
    ap.add_argument("--master-port", type=int, default=29611)
    ap.add_argument("--chunk-tokens", type=int, default=256)
    args = ap.parse_args()

    if args.nproc <= 1:
        _worker(0, 1, args)
    else:
        mp.spawn(_worker, args=(args.nproc, args), nprocs=args.nproc, join=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
