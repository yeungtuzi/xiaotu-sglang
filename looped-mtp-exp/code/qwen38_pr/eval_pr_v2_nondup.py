#!/usr/bin/env python3
"""Offline val_1k evaluator comparing PR v2 Raw Top-2 vs Logit-Space Non-Dup Top-2 vs Free R1_rk34."""

from __future__ import annotations

import argparse
import gc
import json
import pathlib
import time
from typing import Any

import torch
import torch.nn.functional as F

from model_trainable_qwen38_mtp import TrainableQwen38MTP
from step2_train_pr_ddp import _extract_topk_probs_ids, _load_shards, _simulate_from_topk


def _nondup_topk(
    pr_tp4: torch.Tensor,  # [N, K-1, 4]
    pr_ti4: torch.Tensor,  # [N, K-1, 4]
    r1_ti2: torch.Tensor,  # [N, K-1, 2]
) -> tuple[torch.Tensor, torch.Tensor]:
    is_dup = (pr_ti4.unsqueeze(-1) == r1_ti2.unsqueeze(-2)).any(dim=-1)
    clean_p = torch.where(is_dup, torch.full_like(pr_tp4, -1.0), pr_tp4)
    sel = torch.topk(clean_p, 2, dim=-1)
    out_p = sel.values.clamp_min(0.0)
    out_i = torch.gather(pr_ti4, -1, sel.indices)
    return out_p, out_i


@torch.no_grad()
def _collect_eval(
    model_dir: pathlib.Path,
    ckpt_path: pathlib.Path,
    val_samples: list[dict[str, Any]],
    hot_64k: torch.Tensor,
    hot_32k: torch.Tensor,
    *,
    enable_pr: bool,
    pr_version: int,
    dev: torch.device,
) -> dict[str, torch.Tensor]:
    t0 = time.time()
    mtp = (
        TrainableQwen38MTP.from_pretrained(
            model_dir,
            enable_pr=enable_pr,
            pr_rank=640,
            pr_version=pr_version,
            init_ckpt=ckpt_path,
            dtype=torch.bfloat16,
        )
        .to(dev)
        .eval()
    )
    mtp.embed_tokens_weight = mtp.embed_tokens_weight.to(dev)
    mtp.lm_head_weight = mtp.lm_head_weight.to(dev)

    K = 6
    b64p, b64i, b32p, b32i, gt_all = [], [], [], [], []
    p64p, p64i, p32p, p32i, hp_all = [], [], [], [], []
    for s_idx, sample in enumerate(val_samples):
        ids = sample["input_ids"].to(dev, dtype=torch.long).unsqueeze(0)
        hs = sample["hidden_states"].to(dev, dtype=torch.bfloat16).unsqueeze(0)
        t_ids = sample["teacher_top_ids"].to(dev, dtype=torch.long)
        prompt_len = int(sample["prompt_len"])
        L = int(ids.shape[1])
        ids_ext = torch.cat(
            [
                ids[0].cpu(),
                torch.tensor(
                    [int(sample.get("next_token_id", int(t_ids[-1, 0].item())))],
                    dtype=torch.long,
                ),
            ]
        )
        s_start = prompt_len - 1
        n_pos = (L - K) - s_start
        if n_pos <= 0:
            continue
        T0 = L - 1
        f_prev, kv0 = mtp.forward_one_pass(
            ids[:, 1:L], hs[:, :T0], torch.arange(T0, device=dev, dtype=torch.long)
        )
        ancestor_kvs = []
        s64p, s64i, s32p, s32i, sgt = [], [], [], [], []
        sp64p, sp64i, sp32p, sp32i, shp = [], [], [], [], []
        for k in range(K):
            Tk = L - 1 - k
            if k == 0:
                h_in_k = hs[:, :T0]
                f_cur, kv_pref, ext_kv = f_prev, kv0, None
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

            z = F.linear(
                f_cur[0, s_start : s_start + n_pos].to(mtp.lm_head_weight.dtype),
                mtp.lm_head_weight,
            )
            tp4, ti4 = _extract_topk_probs_ids(z, 4, hot_64k)
            s64p.append(tp4.cpu())
            s64i.append(ti4.cpu())
            tp4_32, ti4_32 = _extract_topk_probs_ids(z, 4, hot_32k)
            s32p.append(tp4_32.cpu())
            s32i.append(ti4_32.cpu())
            del z
            sgt.append(ids_ext[s_start + 2 + k : s_start + 2 + k + n_pos])

            if enable_pr and k < K - 1:
                h_pr = (
                    mtp.apply_pr_self_query(h_in_k, f_cur)
                    if pr_version == 2
                    else mtp.apply_pr_self_query(f_cur)
                )
                f_pr_raw, _ = mtp.forward_one_pass(
                    ids[:, 1 + k : L],
                    h_pr,
                    torch.arange(k, k + Tk, device=dev, dtype=torch.long),
                    prefix_kv=kv_pref,
                    extra_self_kvs=ext_kv,
                )
                f_pr = mtp.apply_pr_out_adapter(f_pr_raw)
                shp.append(mtp.compute_pr_halt_prob(f_cur)[0, s_start : s_start + n_pos].cpu())
                zp = F.linear(
                    f_pr[0, s_start : s_start + n_pos].to(mtp.lm_head_weight.dtype),
                    mtp.lm_head_weight,
                )
                ptp4, pti4 = _extract_topk_probs_ids(zp, 4, hot_64k)
                sp64p.append(ptp4.cpu())
                sp64i.append(pti4.cpu())
                ptp4_32, pti4_32 = _extract_topk_probs_ids(zp, 4, hot_32k)
                sp32p.append(ptp4_32.cpu())
                sp32i.append(pti4_32.cpu())
                del zp
            f_prev = f_cur

        b64p.append(torch.stack(s64p, 1))
        b64i.append(torch.stack(s64i, 1))
        b32p.append(torch.stack(s32p, 1))
        b32i.append(torch.stack(s32i, 1))
        gt_all.append(torch.stack(sgt, 1))
        if enable_pr:
            p64p.append(torch.stack(sp64p, 1))
            p64i.append(torch.stack(sp64i, 1))
            p32p.append(torch.stack(sp32p, 1))
            p32i.append(torch.stack(sp32i, 1))
            hp_all.append(torch.stack(shp, 1))
        if (s_idx + 1) % 100 == 0 and dev.type == "musa" and hasattr(torch, "musa"):
            torch.musa.synchronize()
            torch.musa.empty_cache()

    del mtp
    gc.collect()
    if dev.type == "musa" and hasattr(torch, "musa"):
        torch.musa.synchronize()
        torch.musa.empty_cache()

    out = {
        "64_p": torch.cat(b64p, 0),
        "64_i": torch.cat(b64i, 0),
        "32_p": torch.cat(b32p, 0),
        "32_i": torch.cat(b32i, 0),
        "gt": torch.cat(gt_all, 0),
    }
    if enable_pr:
        out["pr64_p4"] = torch.cat(p64p, 0)
        out["pr64_i4"] = torch.cat(p64i, 0)
        out["pr32_p4"] = torch.cat(p32p, 0)
        out["pr32_i4"] = torch.cat(p32i, 0)
        out["hp"] = torch.cat(hp_all, 0)
    print(f"[eval_nondup] ckpt={ckpt_path.name} done in {time.time() - t0:.1f}s N={out['gt'].shape[0]}", flush=True)
    return out


def main() -> None:
    try:
        import torch_musa  # noqa: F401
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=pathlib.Path, default=pathlib.Path("/data/models/Qwen/Qwen3.8-27B-FP8"))
    ap.add_argument("--control-ckpt", type=pathlib.Path, default=pathlib.Path("/d/qwen38_27b_pr/ckpts/control_50k/best_gamma_ckpt.safetensors"))
    ap.add_argument("--pr-ckpt", type=pathlib.Path, default=pathlib.Path("/d/qwen38_27b_pr/ckpts/pr_v2_50k/best_gamma_ckpt.safetensors"))
    ap.add_argument("--pr-version", type=int, default=2)
    ap.add_argument("--val-shards", type=pathlib.Path, default=pathlib.Path("/d/qwen38_27b_pr/shards_50k/val_1k"))
    ap.add_argument("--hot-32k", type=pathlib.Path, default=pathlib.Path("/h/qwen38_27b_pr/token_maps/qwen38_27b_onpolicy_32k.pt"))
    ap.add_argument("--hot-64k", type=pathlib.Path, default=pathlib.Path("/h/qwen38_27b_pr/token_maps/qwen38_27b_onpolicy_64k.pt"))
    ap.add_argument("--out-json", type=pathlib.Path, required=True)
    args = ap.parse_args()

    dev = torch.device("musa:0" if hasattr(torch, "musa") and torch.musa.is_available() else "cpu")
    val_samples = _load_shards([args.val_shards], rank=0, world_size=1)
    hot_64k = torch.load(str(args.hot_64k), map_location="cpu", weights_only=False).to(dev, dtype=torch.long)
    hot_32k = torch.load(str(args.hot_32k), map_location="cpu", weights_only=False).to(dev, dtype=torch.long)

    ctrl = _collect_eval(
        args.model_dir, args.control_ckpt, val_samples, hot_64k, hot_32k,
        enable_pr=False, pr_version=1, dev=dev,
    )
    pr = _collect_eval(
        args.model_dir, args.pr_ckpt, val_samples, hot_64k, hot_32k,
        enable_pr=True, pr_version=args.pr_version, dev=dev,
    )

    gt = pr["gt"]
    N = int(gt.shape[0])
    nd64_p, nd64_i = _nondup_topk(pr["pr64_p4"], pr["pr64_i4"], pr["64_i"][:, :5, :2])
    nd32_p, nd32_i = _nondup_topk(pr["pr32_p4"], pr["pr32_i4"], pr["32_i"][:, :5, :2])

    depth_diag: dict[str, dict[str, float]] = {}
    for kd in range(5):
        g = gt[:, kd : kd + 1]
        miss2 = ~(pr["64_i"][:, kd, :2] == g).any(-1)
        nm2 = max(int(miss2.sum().item()), 1)
        hit_rk34 = (pr["64_i"][:, kd, 2:4] == g).any(-1)
        hit_raw = (pr["pr64_i4"][:, kd, :2] == g).any(-1)
        hit_nd = (nd64_i[:, kd, :2] == g).any(-1)
        dup_raw = (pr["pr64_i4"][:, kd, :2].unsqueeze(-1) == pr["64_i"][:, kd, :2].unsqueeze(-2)).any(-1).float().mean().item()
        dup_nd = (nd64_i[:, kd, :2].unsqueeze(-1) == pr["64_i"][:, kd, :2].unsqueeze(-2)).any(-1).float().mean().item()
        depth_diag[f"k{kd}"] = {
            "n_miss2": float(nm2),
            "r1_t2": round(float((~miss2).float().mean().item()), 4),
            "P_rk34_given_miss2": round(float((miss2 & hit_rk34).sum().item()) / nm2, 4),
            "P_pr_raw_t2_given_miss2": round(float((miss2 & hit_raw).sum().item()) / nm2, 4),
            "P_pr_nondup_t2_given_miss2": round(float((miss2 & hit_nd).sum().item()) / nm2, 4),
            "P_pr_nondup_novel_vs_rk34": round(float((miss2 & hit_nd & (~hit_rk34)).sum().item()) / nm2, 4),
            "PR_raw_dup_r1t2": round(dup_raw, 4),
            "PR_nondup_dup_r1t2": round(dup_nd, 4),
            "halt_hit2": round(float(pr["hp"][~miss2, kd].mean().item()), 4),
            "halt_miss2": round(float(pr["hp"][miss2, kd].mean().item()), 4),
        }

    # Move tensors to dev for fast tree simulation
    c64p, c64i = ctrl["64_p"].to(dev), ctrl["64_i"].to(dev)
    c32p, c32i = ctrl["32_p"].to(dev), ctrl["32_i"].to(dev)
    p64p, p64i = pr["64_p"].to(dev), pr["64_i"].to(dev)
    p32p, p32i = pr["32_p"].to(dev), pr["32_i"].to(dev)
    raw64p, raw64i = pr["pr64_p4"][:, :, :2].to(dev), pr["pr64_i4"][:, :, :2].to(dev)
    raw32p, raw32i = pr["pr32_p4"][:, :, :2].to(dev), pr["pr32_i4"][:, :, :2].to(dev)
    nd64p_d, nd64i_d = nd64_p.to(dev), nd64_i.to(dev)
    nd32p_d, nd32i_d = nd32_p.to(dev), nd32_i.to(dev)
    hp_d = pr["hp"].to(dev)
    gt_d = gt.to(dev)

    results: dict[str, Any] = {
        "n_pos": N,
        "depth_diag_64k": depth_diag,
        "control": {},
        "control_free_rk34": {},
        "pr_raw": {},
        "pr_nondup": {},
    }

    for vname, cp, ci, pp, pi, rp, ri, np_, ni in [
        ("64k", c64p, c64i, p64p, p64i, raw64p, raw64i, nd64p_d, nd64i_d),
        ("32k", c32p, c32i, p32p, p32i, raw32p, raw32i, nd32p_d, nd32i_d),
    ]:
        for K in (5, 6):
            gk = gt_d[:, :K]
            for M in (16, 24):
                key = f"{vname}_K{K}_M{M}"
                results["control"][key] = _simulate_from_topk(
                    cp[:, :K, :2], ci[:, :K, :2], gk, K=K, topk=2, tree_budget=M,
                )
                results["control_free_rk34"][key] = _simulate_from_topk(
                    cp[:, :K, :2], ci[:, :K, :2], gk, K=K, topk=2, tree_budget=M,
                    pr_tp=cp[:, :K - 1, 2:4], pr_ti=ci[:, :K - 1, 2:4],
                    all_halt_p=torch.zeros((N, K - 1), device=dev), pr_score_scale=1.0,
                )
                results["pr_raw"][key] = {}
                results["pr_nondup"][key] = {}
                for sc in (0.5, 1.0, 2.0, 5.0, 10.0):
                    results["pr_raw"][key][str(sc)] = _simulate_from_topk(
                        pp[:, :K, :2], pi[:, :K, :2], gk, K=K, topk=2, tree_budget=M,
                        pr_tp=rp[:, :K - 1], pr_ti=ri[:, :K - 1],
                        all_halt_p=hp_d[:, :K - 1], pr_score_scale=sc,
                    )
                    results["pr_nondup"][key][str(sc)] = _simulate_from_topk(
                        pp[:, :K, :2], pi[:, :K, :2], gk, K=K, topk=2, tree_budget=M,
                        pr_tp=np_[:, :K - 1], pr_ti=ni[:, :K - 1],
                        all_halt_p=hp_d[:, :K - 1], pr_score_scale=sc,
                    )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved non-dup eval to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
