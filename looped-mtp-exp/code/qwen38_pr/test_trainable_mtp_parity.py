#!/usr/bin/env python3
"""Step 3.0 parity & gradient test for TrainableQwen38MTP on musa:0 vs CPU and live SGLang."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.request
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from model_trainable_qwen38_mtp import (
    Qwen38MTPConfig,
    TrainableQwen38MTP,
    dequant_fp8_block128,
    quantize_fp8_block128,
)

MODEL_DIR = pathlib.Path("/data/models/Qwen/Qwen3.8-27B-FP8")
HS_BIN_SENTINEL = -987654321.0


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().cpu().to(torch.float64).reshape(-1)
    bf = b.detach().cpu().to(torch.float64).reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().cpu().to(torch.float64).reshape(-1)
    bf = b.detach().cpu().to(torch.float64).reshape(-1)
    return float((af - bf).norm() / bf.norm().clamp_min(1e-12))


def test_cpu_vs_musa_and_fp8_roundtrip() -> dict[str, Any]:
    print("=== Test 1: FP8 block-[128,128] roundtrip + CPU vs MUSA forward/backward parity ===", flush=True)
    cfg = Qwen38MTPConfig.from_model_dir(MODEL_DIR)
    print(f"Loaded config: {cfg}", flush=True)

    # Load full pretrained MTP on CPU and move a copy to musa:0
    m_cpu = TrainableQwen38MTP.from_pretrained(MODEL_DIR, enable_pr=True, dtype=torch.bfloat16)
    # Give PR self-query and halt gate small non-zero weights so PR gradients flow too
    with torch.no_grad():
        torch.manual_seed(123)
        m_cpu.pr_self_query_up.weight.normal_(mean=0.0, std=0.01)
        m_cpu.pr_halt_proj.weight.normal_(mean=0.0, std=0.01)

    m_musa = TrainableQwen38MTP(cfg, enable_pr=True, dtype=torch.bfloat16)
    m_musa.load_state_dict(m_cpu.state_dict(), strict=True)
    m_musa.embed_tokens_weight = m_cpu.embed_tokens_weight.to("musa:0")
    m_musa.lm_head_weight = m_cpu.lm_head_weight.to("musa:0")
    m_musa.to("musa:0")

    # FP8 block-[128,128] roundtrip test on dequantized -> requant -> dequantized weights
    fp8_sd = m_cpu.export_mtp_fp8_state_dict()
    fp8_roundtrip_cos: dict[str, float] = {}
    hf_map = m_cpu._hf_name_map()
    for name in [
        "mtp.layers.0.self_attn.q_proj.weight",
        "mtp.layers.0.self_attn.k_proj.weight",
        "mtp.layers.0.self_attn.v_proj.weight",
        "mtp.layers.0.self_attn.o_proj.weight",
        "mtp.layers.0.mlp.gate_proj.weight",
        "mtp.layers.0.mlp.up_proj.weight",
        "mtp.layers.0.mlp.down_proj.weight",
    ]:
        orig_w = hf_map[name].detach()
        deq_w = dequant_fp8_block128(
            fp8_sd[name], fp8_sd[name[:-7] + ".weight_scale_inv"], block_size=128
        )
        c = _cos(orig_w, deq_w)
        fp8_roundtrip_cos[name] = round(c, 6)
        assert c > 0.999, f"FP8 roundtrip cos too low for {name}: {c}"
    print(f"FP8 block-128 roundtrip cos: {fp8_roundtrip_cos}", flush=True)

    # Synthetic input T=64, 3-step unroll + PR branch
    torch.manual_seed(77)
    T = 64
    input_ids_cpu = torch.randint(100, 10000, (1, T), dtype=torch.long)
    hidden_cpu = torch.randn(1, T, cfg.hidden_size, dtype=torch.bfloat16)
    pos_cpu = torch.arange(T, dtype=torch.long)

    def _run_fwd_bwd(mod: TrainableQwen38MTP, dev: torch.device) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        mod.zero_grad(set_to_none=True)
        ids = input_ids_cpu.to(dev)
        h0 = hidden_cpu.to(dev)
        pos = pos_cpu.to(dev)
        f0, kv0 = mod.forward_one_pass(ids[:, :-2], h0[:, :-2], pos[:-2])
        f1, kv1 = mod.forward_one_pass(ids[:, 1:-1], f0, pos[1:-1], prefix_kv=kv0)
        f2, _ = mod.forward_one_pass(
            ids[:, 2:], f1, pos[2:], prefix_kv=kv0, extra_self_kvs=[kv1]
        )
        halt_p = mod.compute_pr_halt_prob(f0.detach())
        h_pr = mod.apply_pr_self_query(f0.detach())
        f_pr, _ = mod.forward_one_pass(ids[:, :-2], h_pr, pos[:-2], prefix_kv=kv0)

        logits_sub = F.linear(f2, mod.lm_head_weight[:1024]).float()
        logits_pr = F.linear(f_pr, mod.lm_head_weight[:1024]).float()
        loss = (
            logits_sub.pow(2).mean()
            + logits_pr.pow(2).mean()
            + ((1.0 - halt_p) * f_pr.float().pow(2).mean(dim=-1)).mean()
        )
        loss.backward()
        outs = {"f0": f0, "f1": f1, "f2": f2, "f_pr": f_pr, "halt_p": halt_p, "loss": loss}
        grads: dict[str, torch.Tensor] = {}
        for n, p in mod.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Non-finite grad for {n} on {dev}"
                grads[n] = p.grad.detach().cpu()
        return outs, grads

    outs_cpu, grads_cpu = _run_fwd_bwd(m_cpu, torch.device("cpu"))
    outs_musa, grads_musa = _run_fwd_bwd(m_musa, torch.device("musa:0"))
    torch.musa.synchronize()

    fwd_cos = {k: round(_cos(outs_musa[k], outs_cpu[k]), 6) for k in ["f0", "f1", "f2", "f_pr", "halt_p"]}
    grad_cos: dict[str, float] = {}
    min_grad_cos = 1.0
    for n in grads_cpu:
        c = _cos(grads_musa[n], grads_cpu[n])
        grad_cos[n] = round(c, 6)
        min_grad_cos = min(min_grad_cos, c)
        assert c > 0.995, f"Grad cos < 0.995 for {n}: {c}"
    print(f"Forward cos (MUSA vs CPU): {fwd_cos}", flush=True)
    print(f"Min backward grad cos (MUSA vs CPU across {len(grad_cos)} tensors): {min_grad_cos:.6f}", flush=True)
    for k, v in sorted(grad_cos.items()):
        print(f"  grad[{k}]: cos={v:.6f}", flush=True)

    return {
        "fp8_roundtrip_cos": fp8_roundtrip_cos,
        "fwd_cos": fwd_cos,
        "min_grad_cos": round(min_grad_cos, 6),
        "grad_cos": grad_cos,
    }


def _http_post_json(url: str, body: dict[str, Any], timeout: float = 120.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _load_hs_bin(hs_raw: Any, L: int, H: int = 5120) -> torch.Tensor:
    item = hs_raw[0] if isinstance(hs_raw, list) else hs_raw
    if isinstance(item, list) and len(item) >= 4 and float(item[0]) == HS_BIN_SENTINEL:
        rows = int(round(float(item[1])))
        cols = int(round(float(item[2])))
        bin_path = bytes(int(round(float(b))) for b in item[3:]).decode("utf-8")
        try:
            arr = np.fromfile(bin_path, dtype=np.uint8)
            hs = torch.from_numpy(arr.copy()).view(torch.bfloat16).view(rows, cols)
        finally:
            try:
                os.unlink(bin_path)
            except OSError:
                pass
    else:
        hs = torch.tensor(item, dtype=torch.bfloat16)
    assert hs.shape == (L, H), f"Unexpected hs shape {tuple(hs.shape)} vs {(L, H)}"
    return hs


def test_live_sglang_parity_and_chat_template(
    *,
    server_url: str,
    prompts_path: pathlib.Path,
) -> dict[str, Any]:
    from transformers import AutoTokenizer

    print("\n=== Test 2: Chat template + Live SGLang hidden_states -> Zero-Shot MTP Parity ===", flush=True)
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
    prompts = json.loads(prompts_path.read_text(encoding="utf-8"))[:4]

    # Verify chat_template enable_thinking=False does not need extra <think> append
    sample_msgs = [{"role": "user", "content": "Write a hello world in Python."}]
    tpl = tok.apply_chat_template(sample_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    print(f"Chat template tail (enable_thinking=False): {tpl[-40:]!r}", flush=True)
    assert tpl.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")

    m_musa = TrainableQwen38MTP.from_pretrained(MODEL_DIR, enable_pr=True, dtype=torch.bfloat16).to("musa:0")
    m_musa.embed_tokens_weight = m_musa.embed_tokens_weight.to("musa:0")
    m_musa.lm_head_weight = m_musa.lm_head_weight.to("musa:0")
    m_musa.eval()

    results_pos0 = {"k0_hit": 0, "k1_hit": 0, "k2_hit": 0, "tot": 0, "tok_vs_target_top1_cos": []}
    results_pos1 = {"k0_hit": 0, "k1_hit": 0, "k2_hit": 0, "tot": 0}
    target_self_agree = 0
    target_tot = 0

    with torch.no_grad():
        for p_idx, p in enumerate(prompts):
            p_ids = [int(x) for x in p["input_ids"]]
            gen = _http_post_json(
                f"{server_url}/generate",
                {
                    "input_ids": p_ids,
                    "sampling_params": {"temperature": 0.0, "max_new_tokens": 128},
                    "stream": False,
                },
            )
            resp_ids = [int(x) for x in gen["output_ids"]]
            full_ids = p_ids + resp_ids
            prompt_len = len(p_ids)
            L = len(full_ids)

            ext = _http_post_json(
                f"{server_url}/generate",
                {
                    "input_ids": full_ids,
                    "sampling_params": {"max_new_tokens": 1, "temperature": 0.0, "ignore_eos": True},
                    "stream": False,
                    "return_logprob": True,
                    "logprob_start_len": max(0, prompt_len - 1),
                    "top_logprobs_num": 5,
                    "return_hidden_states": True,
                },
            )
            meta = ext["meta_info"]
            hs = _load_hs_bin(meta["hidden_states"], L, 5120).to("musa:0")  # [L, 5120]
            assert torch.isfinite(hs).all(), f"Non-finite hidden_states in prompt {p_idx}"

            # Check target lm_head alignment against input_top_logprobs
            in_top = meta["input_top_logprobs"]
            lp_start = max(0, prompt_len - 1)
            for j in range(1, len(in_top)):
                t = lp_start + j - 1
                teach_top1 = int(in_top[j][0][1])
                logits_t = F.linear(hs[t].unsqueeze(0), m_musa.lm_head_weight)
                pred_t = int(logits_t.argmax(dim=-1).item())
                if pred_t == teach_top1:
                    target_self_agree += 1
                target_tot += 1

            ids_t = torch.tensor(full_ids, device="musa:0", dtype=torch.long).unsqueeze(0)
            hs_in = hs[:-1].unsqueeze(0)  # [1, L-1, 5120]
            tok_in = ids_t[:, 1:]  # [1, L-1]
            T = tok_in.shape[1]

            # Evaluate BOTH pos=arange(0, T) (matching _draft_extend_for_prefill!) and pos=arange(1, T+1)
            for pos_offset, bucket in [(0, results_pos0), (1, results_pos1)]:
                pos0 = torch.arange(pos_offset, T + pos_offset, device="musa:0", dtype=torch.long)
                f0, kv0 = m_musa.forward_one_pass(tok_in, hs_in, pos0)
                f1, kv1 = m_musa.forward_one_pass(tok_in[:, 1:], f0[:, :-1], pos0[1:], prefix_kv=(kv0[0][:, :, :-1], kv0[1][:, :, :-1]))
                f2, _ = m_musa.forward_one_pass(
                    tok_in[:, 2:],
                    f1[:, :-1],
                    pos0[2:],
                    prefix_kv=(kv0[0][:, :, :-2], kv0[1][:, :, :-2]),
                    extra_self_kvs=[(kv1[0][:, :, :-1], kv1[1][:, :, :-1])],
                )
                l0 = F.linear(f0[0], m_musa.lm_head_weight).argmax(-1)
                l1 = F.linear(f1[0], m_musa.lm_head_weight).argmax(-1)
                l2 = F.linear(f2[0], m_musa.lm_head_weight).argmax(-1)

                # Supervise response positions t >= prompt_len - 1, where pos t predicts full_ids[t+2+k]
                t_start = prompt_len - 1
                t_end = L - 4  # so t + 2 + 2 < L
                for t in range(t_start, t_end):
                    h0 = int(l0[t].item() == full_ids[t + 2])
                    h1 = int(l1[t].item() == full_ids[t + 3])
                    h2 = int(l2[t].item() == full_ids[t + 4])
                    bucket["k0_hit"] += h0
                    bucket["k1_hit"] += h0 * h1
                    bucket["k2_hit"] += h0 * h1 * h2
                    bucket["tot"] += 1

    def _summarize(b: dict[str, int]) -> dict[str, Any]:
        tot = max(b["tot"], 1)
        a0 = b["k0_hit"] / tot
        a1 = b["k1_hit"] / tot
        a2 = b["k2_hit"] / tot
        # simulated chain gamma for K=3 steps (bonus 1 + p0 + p0*p1 + p0*p1*p2)
        return {
            "tot_positions": b["tot"],
            "k0_top1_acc": round(a0, 4),
            "k0_k1_exact_prefix": round(a1, 4),
            "k0_k1_k2_exact_prefix": round(a2, 4),
            "sim_gamma_chain_k3": round(1.0 + a0 + a1 + a2, 4),
        }

    s0 = _summarize(results_pos0)
    s1 = _summarize(results_pos1)
    tgt_acc = round(target_self_agree / max(target_tot, 1), 4)
    print(f"Target FP8 hidden_states -> BF16 lm_head top1 agreement vs SGLang: {tgt_acc} ({target_self_agree}/{target_tot})", flush=True)
    print(f"MTP zero-shot parity (pos_offset=0, SGLang exact): {s0}", flush=True)
    print(f"MTP zero-shot parity (pos_offset=1, control ref): {s1}", flush=True)
    assert tgt_acc > 0.90, f"Target lm_head alignment failed: {tgt_acc}"
    assert s0["k0_top1_acc"] >= 0.65, f"MTP k=0 zero-shot acc too low: {s0}"
    return {
        "target_bf16_lm_head_vs_fp8_sglang_top1": tgt_acc,
        "mtp_pos0": s0,
        "mtp_pos1": s1,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-url", default=None)
    ap.add_argument("--prompts", type=pathlib.Path, default=pathlib.Path("/h/looped_mtp/prompts_val64_short.json"))
    ap.add_argument("--out-json", type=pathlib.Path, default=pathlib.Path("/h/qwen38_27b_pr/results/step3_0_parity.json"))
    args = ap.parse_args()

    res: dict[str, Any] = {}
    res["unit"] = test_cpu_vs_musa_and_fp8_roundtrip()
    if args.server_url:
        res["live"] = test_live_sglang_parity_and_chat_template(
            server_url=args.server_url.rstrip("/"), prompts_path=args.prompts
        )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"Saved parity report to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
