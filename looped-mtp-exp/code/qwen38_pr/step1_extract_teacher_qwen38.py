#!/usr/bin/env python3
"""Stage 1: On-policy Teacher generation + hidden_states + top-K logprob extraction for Qwen3.8-27B-FP8.

Adapts QFN extraction pipeline for pure Dense 27B (`hidden_size=5120`, 8x TP=1 parallel SGLang servers):
- Strict on-policy generation (`max_new_tokens=256`, `max_seq_len=2048`) from Prompt-only `.jsonl`.
- Clean Qwen3.8 ChatML template (`enable_thinking=False` natively appends `<think>\\n\\n</think>\\n\\n`).
- Binary BF16 hidden-state transfer (`QFNMX_HS_BIN_DIR`) for `[L, 5120]` tensors with finiteness check.
- Multi-rank sharded Pass A (`--stage pass_a`) & Pass B (`--stage pass_b`), `--resume`, and manifest merger.
"""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
import os
import pathlib
import re
import threading
import time
import urllib.request
from typing import Any, Optional

import numpy as np
import torch


HS_BIN_SENTINEL = -987654321.0
HIDDEN_DIM = 5120


def _http_post_json(url: str, body: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _apply_template_prompt(
    tokenizer: Any,
    record: dict[str, Any],
    *,
    enable_thinking: bool = False,
) -> tuple[str, Optional[str]]:
    msgs = list(record["messages"])
    tools = record.get("tools") or None
    existing_resp = None

    if msgs and msgs[-1].get("role") == "assistant" and record.get("_split_last_assistant", False):
        existing_resp = msgs[-1].get("content", "")
        msgs = msgs[:-1]

    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
        "enable_thinking": bool(enable_thinking),
    }
    if tools:
        kwargs["tools"] = tools

    try:
        prompt_text = tokenizer.apply_chat_template(msgs, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        try:
            prompt_text = tokenizer.apply_chat_template(msgs, **kwargs)
        except TypeError:
            kwargs.pop("tools", None)
            prompt_text = tokenizer.apply_chat_template(msgs, **kwargs)

    # Note: Qwen3.8-27B chat_template.jinja already emits '<think>\n\n</think>\n\n'
    # when enable_thinking=False; guard only if a custom template omitted it.
    if not enable_thinking and "<think>" not in prompt_text[-48:]:
        prompt_text = prompt_text + "<think>\n\n</think>\n\n"
    return prompt_text, existing_resp


def _load_hidden_states_tensor(
    hs_raw: Any,
    expected_len: int,
    hidden_dim: int = HIDDEN_DIM,
) -> torch.Tensor:
    if not hs_raw:
        raise RuntimeError("Empty hidden_states payload")

    item = hs_raw[0] if isinstance(hs_raw, list) else hs_raw
    if (
        isinstance(item, list)
        and len(item) >= 4
        and isinstance(item[0], (int, float))
        and float(item[0]) == HS_BIN_SENTINEL
    ):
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

    if hs.shape != (expected_len, hidden_dim):
        raise RuntimeError(
            f"Expected hidden_states shape ({expected_len}, {hidden_dim}), got {tuple(hs.shape)}"
        )
    if not torch.isfinite(hs).all():
        raise RuntimeError("Non-finite hidden_states detected (NaN/Inf)")
    return hs


def _align_teacher_top_logprobs(
    in_top: Any,
    out_top: Any,
    L: int,
    top_k: int,
    lp_start: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    expected_len = L - lp_start
    if in_top is None or len(in_top) != expected_len:
        raise RuntimeError(
            f"Unexpected input_top_logprobs length {None if in_top is None else len(in_top)} "
            f"vs expected L-lp_start={expected_len} (L={L}, lp_start={lp_start})"
        )

    top_ids = torch.zeros((L, top_k), dtype=torch.int32)
    top_lps = torch.full((L, top_k), -1e4, dtype=torch.float16)

    for j in range(1, expected_len):
        entries = in_top[j]
        if not entries:
            continue
        t = lp_start + j - 1
        if t < 0 or t >= L:
            continue
        m = min(len(entries), top_k)
        for k_i in range(m):
            lp_val, tok_id, _ = entries[k_i]
            top_ids[t, k_i] = int(tok_id)
            top_lps[t, k_i] = float(lp_val)

    last_entries = out_top[0] if out_top else None
    if last_entries:
        m = min(len(last_entries), top_k)
        for k_i in range(m):
            lp_val, tok_id, _ = last_entries[k_i]
            top_ids[L - 1, k_i] = int(tok_id)
            top_lps[L - 1, k_i] = float(lp_val)

    if not torch.isfinite(top_lps[lp_start:]).all():
        raise RuntimeError("Non-finite teacher_top_logprobs detected")
    return top_ids, top_lps


def _run_pass_a_record(
    *,
    idx: int,
    record: dict[str, Any],
    tokenizer: Any,
    server_url: str,
    max_new_tokens: int,
    max_seq_len: int,
    gen_temperature: float,
    enable_thinking: bool,
    http_timeout: float = 300.0,
) -> dict[str, Any]:
    prompt_text, _ = _apply_template_prompt(
        tokenizer, record, enable_thinking=enable_thinking
    )
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    if len(prompt_ids) >= max_seq_len - 8:
        raise RuntimeError(f"Record {idx} prompt too long: {len(prompt_ids)}")

    avail_new = min(int(max_new_tokens), int(max_seq_len - len(prompt_ids)))
    gen_body = {
        "input_ids": prompt_ids,
        "sampling_params": {
            "temperature": float(gen_temperature),
            "top_p": 0.95 if gen_temperature > 0 else 1.0,
            "max_new_tokens": avail_new,
            "ignore_eos": False,
        },
        "stream": False,
        "return_logprob": False,
    }
    gen_out = _http_post_json(f"{server_url}/generate", gen_body, timeout=http_timeout)
    resp_ids = [int(x) for x in gen_out["output_ids"]]
    full_ids = (prompt_ids + resp_ids)[:max_seq_len]
    prompt_len = min(len(prompt_ids), len(full_ids))
    L = len(full_ids)
    # Require >= 6 generated tokens so K=5 multi-step unroll has valid positions
    if L < 8 or (L - prompt_len) < 6:
        raise RuntimeError(f"Record {idx} too short: L={L}, prompt_len={prompt_len}, gen={L-prompt_len}")

    return {
        "idx": idx,
        "sample_id": str(record.get("sample_id", idx)),
        "source": str(record.get("source", "unknown")),
        "category": str(record.get("category", "unknown")),
        "domain": str(record.get("domain", "unknown")),
        "variant": str(record.get("variant", "unknown")),
        "full_ids": full_ids,
        "prompt_len": prompt_len,
    }


def _run_pass_b_record(
    *,
    pass_a_row: dict[str, Any],
    server_url: str,
    top_k: int,
    save_hidden_states: str,
    logprob_prompt_tail: bool = True,
    http_timeout: float = 300.0,
) -> dict[str, Any]:
    idx = int(pass_a_row["idx"])
    full_ids = [int(x) for x in pass_a_row["full_ids"]]
    prompt_len = int(pass_a_row["prompt_len"])
    L = len(full_ids)
    if L < 8 or (L - prompt_len) < 6:
        raise RuntimeError(f"Record {idx} too short: L={L}, prompt_len={prompt_len}")

    lp_start = max(0, prompt_len - 1) if logprob_prompt_tail else 0
    ext_body = {
        "input_ids": full_ids,
        "sampling_params": {
            "max_new_tokens": 1,
            "temperature": 0.0,
            "ignore_eos": True,
        },
        "stream": False,
        "return_logprob": True,
        "logprob_start_len": lp_start,
        "top_logprobs_num": int(top_k),
        "return_hidden_states": (save_hidden_states == "full"),
    }
    ext_out = _http_post_json(f"{server_url}/generate", ext_body, timeout=http_timeout)
    meta = ext_out["meta_info"]

    top_ids, top_lps = _align_teacher_top_logprobs(
        meta.get("input_top_logprobs"),
        meta.get("output_top_logprobs"),
        L,
        top_k,
        lp_start=lp_start,
    )
    next_tok = int(ext_out["output_ids"][0]) if ext_out.get("output_ids") else int(top_ids[L - 1, 0])

    sample: dict[str, Any] = {
        "idx": idx,
        "sample_id": str(pass_a_row.get("sample_id", idx)),
        "source": str(pass_a_row.get("source", "unknown")),
        "category": str(pass_a_row.get("category", "unknown")),
        "domain": str(pass_a_row.get("domain", "unknown")),
        "variant": str(pass_a_row.get("variant", "unknown")),
        "input_ids": torch.tensor(full_ids, dtype=torch.int32),
        "prompt_len": prompt_len,
        "next_token_id": next_tok,
        "teacher_top_ids": top_ids,
        "teacher_top_logprobs": top_lps,
    }
    if save_hidden_states == "full":
        sample["hidden_states"] = _load_hidden_states_tensor(
            meta.get("hidden_states"), L, hidden_dim=HIDDEN_DIM
        )
    return sample


def format_disk_budget_report(
    total_tokens: int,
    n_samples: int,
    top_k: int,
    hidden_dim: int = HIDDEN_DIM,
) -> dict[str, Any]:
    bytes_tok_no_hs = 4 + 6 * top_k
    bytes_tok_full_hs = bytes_tok_no_hs + 2 * hidden_dim
    gib = float(1024**3)
    mean_len = total_tokens / max(n_samples, 1)
    return {
        "observed_samples": n_samples,
        "observed_tokens": total_tokens,
        "mean_seq_len": round(mean_len, 1),
        "bytes_per_token": bytes_tok_full_hs,
        "observed_GiB": round(total_tokens * bytes_tok_full_hs / gib, 3),
        "projected_45055_GiB": round(45055 * mean_len * bytes_tok_full_hs / gib, 2),
    }


def _run_pass_a_stage(args: argparse.Namespace) -> dict[str, Any]:
    from transformers import AutoTokenizer

    pass_a_path = pathlib.Path(args.pass_a_jsonl)
    pass_a_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, trust_remote_code=True)
    server_urls = [u.strip().rstrip("/") for u in str(args.server_url).split(",") if u.strip()]
    if not server_urls:
        raise ValueError(f"Empty --server-url: {args.server_url!r}")

    indexed_records: list[tuple[int, dict[str, Any]]] = []
    with pathlib.Path(args.input_jsonl).open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            if args.max_samples is not None and idx >= args.max_samples:
                break
            if (idx % args.shard_world) == args.shard_rank:
                indexed_records.append((idx, json.loads(line)))

    seen_idx: set[int] = set()
    if args.resume and pass_a_path.exists():
        with pass_a_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    seen_idx.add(int(json.loads(line)["idx"]))
                except Exception:
                    continue
        indexed_records = [(i, rec) for i, rec in indexed_records if i not in seen_idx]

    t0 = time.perf_counter()
    errors: list[str] = []
    n_todo = len(indexed_records)
    n_ok = 0
    done_cnt = 0
    tot_gen_toks = 0
    tot_seq_toks = 0
    log_step = 50 if n_todo < 1000 else 250
    max_in_flight = max(args.concurrency * 2, 16)
    rec_iter = iter(indexed_records)
    in_flight: dict[Any, int] = {}
    write_lock = threading.Lock()
    out_f = pass_a_path.open("a" if args.resume else "w", encoding="utf-8")

    def _submit_next(pool: ThreadPoolExecutor) -> bool:
        try:
            idx, rec = next(rec_iter)
        except StopIteration:
            return False
        srv = server_urls[idx % len(server_urls)]
        fut = pool.submit(
            _run_pass_a_record,
            idx=idx,
            record=rec,
            tokenizer=tokenizer,
            server_url=srv,
            max_new_tokens=args.max_new_tokens,
            max_seq_len=args.max_seq_len,
            gen_temperature=args.gen_temperature,
            enable_thinking=args.enable_thinking,
            http_timeout=args.http_timeout,
        )
        in_flight[fut] = idx
        return True

    try:
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            while len(in_flight) < max_in_flight and _submit_next(pool):
                pass
            while in_flight:
                done_futs, _ = wait(list(in_flight.keys()), return_when=FIRST_COMPLETED)
                for fut in done_futs:
                    idx = in_flight.pop(fut)
                    done_cnt += 1
                    try:
                        row = fut.result()
                    except Exception as e:
                        errors.append(f"idx={idx}: {e}")
                    else:
                        with write_lock:
                            out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                            n_ok += 1
                            tot_seq_toks += len(row["full_ids"])
                            tot_gen_toks += len(row["full_ids"]) - row["prompt_len"]
                            if n_ok % 50 == 0:
                                out_f.flush()
                    while len(in_flight) < max_in_flight and _submit_next(pool):
                        pass
                    if done_cnt % log_step == 0 or done_cnt == n_todo:
                        elapsed = max(time.perf_counter() - t0, 1e-6)
                        rate = done_cnt / elapsed
                        eta_s = (n_todo - done_cnt) / max(rate, 1e-6)
                        print(
                            f"[pass_a r={args.shard_rank}/{args.shard_world}] "
                            f"{done_cnt}/{n_todo} ok={n_ok} err={len(errors)} "
                            f"rate={rate:.2f}/s eta={eta_s:.1f}s gen_toks/s={tot_gen_toks/elapsed:.1f}",
                            flush=True,
                        )
    finally:
        out_f.flush()
        out_f.close()

    elapsed_s = round(time.perf_counter() - t0, 2)
    stats = {
        "stage": "pass_a",
        "shard_rank": args.shard_rank,
        "shard_world": args.shard_world,
        "n_resumed": len(seen_idx),
        "n_ok": n_ok,
        "n_errors": len(errors),
        "errors_sample": errors[:5],
        "mean_seq_len": round(tot_seq_toks / max(n_ok, 1), 1),
        "mean_gen_len": round(tot_gen_toks / max(n_ok, 1), 1),
        "elapsed_s": elapsed_s,
        "rate_samples_per_s": round(n_ok / max(elapsed_s, 1e-6), 3),
        "gen_toks_per_s": round(tot_gen_toks / max(elapsed_s, 1e-6), 1),
        "pass_a_jsonl": str(pass_a_path),
    }
    stats_path = pass_a_path.with_suffix(".stats.json")
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"[pass_a r={args.shard_rank}] DONE: {json.dumps(stats)}", flush=True)
    return stats


def _scan_existing_shards(out_dir: pathlib.Path, shard_prefix: str) -> tuple[set[int], int]:
    seen_idx: set[int] = set()
    max_num = -1
    for sp in sorted(out_dir.glob(f"{shard_prefix}*.pt")):
        m = re.search(r"(\d+)\.pt$", sp.name)
        if m:
            max_num = max(max_num, int(m.group(1)))
        payload = torch.load(str(sp), map_location="cpu", weights_only=False)
        for item in payload.get("samples", []):
            if "idx" in item:
                seen_idx.add(int(item["idx"]))
    return seen_idx, max_num + 1


def _run_pass_b_stage(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    server_urls = [u.strip().rstrip("/") for u in str(args.server_url).split(",") if u.strip()]
    if not server_urls:
        raise ValueError(f"Empty --server-url: {args.server_url!r}")

    pass_a_paths = [pathlib.Path(p.strip()) for p in str(args.pass_a_jsonl).split(",") if p.strip()]
    rows: list[dict[str, Any]] = []
    for p_path in pass_a_paths:
        with p_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if args.max_samples is not None and int(obj["idx"]) >= args.max_samples:
                    continue
                if (int(obj["idx"]) % args.shard_world) == args.shard_rank:
                    rows.append(obj)

    shard_prefix = f"shard_r{args.shard_rank}_" if args.shard_world > 1 else "shard_"
    seen_idx: set[int] = set()
    shard_idx = 0
    existing_shards: list[str] = []
    if args.resume:
        seen_idx, shard_idx = _scan_existing_shards(out_dir, shard_prefix)
        existing_shards = [str(p) for p in sorted(out_dir.glob(f"{shard_prefix}*.pt"))]
        rows = [r for r in rows if int(r["idx"]) not in seen_idx]

    t0 = time.perf_counter()
    errors: list[str] = []
    n_todo = len(rows)
    n_extracted = 0
    done_cnt = 0
    max_shard_bytes = int(args.max_shard_gb * (1024**3))
    shard_paths: list[str] = list(existing_shards)
    cur_shard: list[dict[str, Any]] = []
    cur_bytes = 0
    tot_tokens = 0
    bytes_per_tok = 4 + 6 * args.top_k + (2 * HIDDEN_DIM if args.save_hidden_states == "full" else 0)

    def _flush_shard() -> None:
        nonlocal cur_shard, cur_bytes, shard_idx
        if not cur_shard:
            return
        sp = out_dir / f"{shard_prefix}{shard_idx:05d}.pt"
        torch.save(
            {
                "samples": cur_shard,
                "meta": {
                    "top_k": args.top_k,
                    "hidden_dim": HIDDEN_DIM,
                    "save_hidden_states": args.save_hidden_states,
                    "n_samples": len(cur_shard),
                    "shard_rank": args.shard_rank,
                    "shard_world": args.shard_world,
                },
            },
            str(sp),
        )
        shard_paths.append(str(sp))
        shard_idx += 1
        cur_shard = []
        cur_bytes = 0

    log_step = 50 if n_todo < 1000 else 250
    max_in_flight = max(args.concurrency * 2, 8)
    row_iter = iter(rows)
    in_flight: dict[Any, int] = {}

    def _submit_next(pool: ThreadPoolExecutor) -> bool:
        try:
            r = next(row_iter)
        except StopIteration:
            return False
        idx = int(r["idx"])
        srv = server_urls[idx % len(server_urls)]
        fut = pool.submit(
            _run_pass_b_record,
            pass_a_row=r,
            server_url=srv,
            top_k=args.top_k,
            save_hidden_states=args.save_hidden_states,
            logprob_prompt_tail=True,
            http_timeout=args.http_timeout,
        )
        in_flight[fut] = idx
        return True

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        while len(in_flight) < max_in_flight and _submit_next(pool):
            pass
        while in_flight:
            done_futs, _ = wait(list(in_flight.keys()), return_when=FIRST_COMPLETED)
            for fut in done_futs:
                idx = in_flight.pop(fut)
                done_cnt += 1
                try:
                    sample = fut.result()
                except Exception as e:
                    errors.append(f"idx={idx}: {e}")
                else:
                    L = int(sample["input_ids"].shape[0])
                    est_b = L * bytes_per_tok
                    if cur_shard and (
                        cur_bytes + est_b > max_shard_bytes
                        or len(cur_shard) >= args.samples_per_shard
                    ):
                        _flush_shard()
                    cur_shard.append(sample)
                    cur_bytes += est_b
                    tot_tokens += L
                    n_extracted += 1
                while len(in_flight) < max_in_flight and _submit_next(pool):
                    pass
                if done_cnt % log_step == 0 or done_cnt == n_todo:
                    elapsed = max(time.perf_counter() - t0, 1e-6)
                    rate = done_cnt / elapsed
                    eta_s = (n_todo - done_cnt) / max(rate, 1e-6)
                    print(
                        f"[pass_b r={args.shard_rank}/{args.shard_world}] "
                        f"{done_cnt}/{n_todo} ok={n_extracted} err={len(errors)} "
                        f"rate={rate:.2f}/s eta={eta_s:.1f}s shards={len(shard_paths)}",
                        flush=True,
                    )

    _flush_shard()
    if n_extracted == 0 and not existing_shards:
        raise RuntimeError(f"Zero valid samples extracted! Errors: {errors[:5]}")

    elapsed_s = round(time.perf_counter() - t0, 2)
    budget = format_disk_budget_report(tot_tokens, max(n_extracted, 1), args.top_k)
    manifest = {
        "stage": "pass_b",
        "shard_rank": args.shard_rank,
        "shard_world": args.shard_world,
        "server_urls": server_urls,
        "n_resumed": len(seen_idx),
        "n_extracted": n_extracted,
        "n_errors": len(errors),
        "errors_sample": errors[:5],
        "top_k": args.top_k,
        "hidden_dim": HIDDEN_DIM,
        "save_hidden_states": args.save_hidden_states,
        "shards": shard_paths,
        "elapsed_s": elapsed_s,
        "rate_samples_per_s": round(n_extracted / max(elapsed_s, 1e-6), 3),
        "disk_budget": budget,
    }
    mf_name = f"manifest_r{args.shard_rank}.json" if args.shard_world > 1 else "manifest.json"
    (out_dir / mf_name).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[pass_b r={args.shard_rank}] DONE ok={n_extracted} err={len(errors)} ({tot_tokens} tok) in {elapsed_s}s", flush=True)
    return manifest


def merge_manifests(shards_dir: pathlib.Path) -> dict[str, Any]:
    parts = sorted(shards_dir.glob("manifest_r*.json"))
    all_shards: list[str] = []
    tot_new = 0
    tot_resumed = 0
    tot_err = 0
    tot_tok = 0
    max_elapsed = 0.0
    for p in parts:
        d = json.loads(p.read_text(encoding="utf-8"))
        all_shards.extend(d.get("shards", []))
        tot_new += int(d.get("n_extracted", 0))
        tot_resumed += int(d.get("n_resumed", 0))
        tot_err += int(d.get("n_errors", 0))
        tot_tok += int(d.get("disk_budget", {}).get("observed_tokens", 0))
        max_elapsed = max(max_elapsed, float(d.get("elapsed_s", 0.0)))
    all_shards = sorted(set(all_shards))
    if not all_shards:
        all_shards = [str(sp) for sp in sorted(shards_dir.glob("shard_*.pt"))]
    disk_bytes = sum(pathlib.Path(sp).stat().st_size for sp in all_shards if pathlib.Path(sp).exists())
    unified = {
        "hidden_dim": HIDDEN_DIM,
        "n_extracted": tot_new + tot_resumed,
        "n_new": tot_new,
        "n_resumed": tot_resumed,
        "n_errors": tot_err,
        "observed_tokens": tot_tok,
        "disk_GiB": round(disk_bytes / (1024**3), 3),
        "pass_b_wall_s": round(max_elapsed, 2),
        "shards": all_shards,
    }
    (shards_dir / "manifest.json").write_text(json.dumps(unified, indent=2) + "\n", encoding="utf-8")
    print(f"[merge_manifests] {shards_dir}: {json.dumps({k: v for k, v in unified.items() if k != 'shards'})}, num_shards={len(all_shards)}", flush=True)
    return unified


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pass_a", "pass_b", "both", "merge"], required=True)
    ap.add_argument("--input-jsonl", type=pathlib.Path, default=None)
    ap.add_argument("--pass-a-jsonl", type=str, default=None)
    ap.add_argument("--out-dir", type=pathlib.Path, default=None)
    ap.add_argument("--shard-rank", type=int, default=0)
    ap.add_argument("--shard-world", type=int, default=1)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--server-url", default="http://127.0.0.1:31100")
    ap.add_argument("--tokenizer-path", default="/data/models/Qwen/Qwen3.8-27B-FP8")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--gen-temperature", type=float, default=0.0)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--save-hidden-states", choices=["full", "none"], default="full")
    ap.add_argument("--max-shard-gb", type=float, default=2.0)
    ap.add_argument("--samples-per-shard", type=int, default=512)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--http-timeout", type=float, default=300.0)
    args = ap.parse_args()

    if args.stage == "merge":
        assert args.out_dir is not None
        merge_manifests(args.out_dir)
        return 0
    if args.stage in ("pass_a", "both"):
        assert args.input_jsonl is not None and args.pass_a_jsonl is not None
        _run_pass_a_stage(args)
    if args.stage in ("pass_b", "both"):
        assert args.pass_a_jsonl is not None and args.out_dir is not None
        _run_pass_b_stage(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
