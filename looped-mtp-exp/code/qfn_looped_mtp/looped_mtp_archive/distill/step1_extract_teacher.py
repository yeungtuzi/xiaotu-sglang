#!/usr/bin/env python3
"""Stage 1: Offline Teacher sampling and supervision extraction for Looped MTP.

Reads multi-turn ChatML .jsonl (supporting optional `tools`), generates target
responses with Qwen-Flash-Next via a running SGLang server (with
`--enable-return-hidden-states` and no speculative decoding), extracts aligned
BF16 `hc_hidden_states` [L, 10240] and Teacher Top-M logprobs, writes rotated
.pt shards, and prints a full disk capacity budget report.
"""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
import os
import pathlib
import random
import re
import threading
import time
import urllib.request
from typing import Any, Optional


def _http_post_json(url: str, body: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def create_smoke_datasets(
    out_dir: pathlib.Path,
    *,
    num_train: int = 40,
    num_val: int = 8,
    seed: int = 42,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Synthesize diverse ChatML prompts (coding, math, reasoning, QA, tool-calling)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    weather_tool = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "City name"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["city"],
                },
            },
        }
    ]
    calc_tool = [
        {
            "type": "function",
            "function": {
                "name": "run_python_math",
                "description": "Evaluate a mathematical expression accurately.",
                "parameters": {
                    "type": "object",
                    "properties": {"expression": {"type": "string"}},
                    "required": ["expression"],
                },
            },
        }
    ]

    templates: list[dict[str, Any]] = [
        {
            "category": "code",
            "messages": [
                {"role": "system", "content": "You are an expert Python & systems engineer."},
                {
                    "role": "user",
                    "content": "Write a concise Python function implementing a thread-safe LRU cache using OrderedDict with O(1) get and put, plus a short test.",
                },
            ],
        },
        {
            "category": "code",
            "messages": [
                {
                    "role": "user",
                    "content": "Explain why Triton kernels use explicit masking for tail tiles and give a 10-line vector-add example.",
                }
            ],
        },
        {
            "category": "math",
            "messages": [
                {
                    "role": "user",
                    "content": "Prove step by step that the sum of the first n odd positive integers equals n^2, and verify for n=7.",
                }
            ],
        },
        {
            "category": "math",
            "messages": [
                {
                    "role": "user",
                    "content": "Compute the eigenvalues and determinant of the 2x2 matrix [[5, 2], [2, 5]]. Show each step clearly.",
                }
            ],
        },
        {
            "category": "tools",
            "tools": weather_tool,
            "messages": [
                {
                    "role": "user",
                    "content": "Check today's weather in Shanghai in celsius before I pack for a trip.",
                }
            ],
        },
        {
            "category": "tools",
            "tools": calc_tool,
            "messages": [
                {
                    "role": "user",
                    "content": "Please calculate (17**3 + 29**2) % 97 using the python math tool.",
                }
            ],
        },
        {
            "category": "multiturn",
            "messages": [
                {"role": "user", "content": "What is speculative decoding in one paragraph?"},
                {
                    "role": "assistant",
                    "content": "Speculative decoding accelerates autoregressive LLM generation by letting a cheap draft model propose K candidate tokens and having the target model verify all K+1 positions in parallel in a single forward pass.",
                },
                {
                    "role": "user",
                    "content": "Now explain why decode throughput depends strongly on mean acceptance length gamma when T_draft << T_verify.",
                },
            ],
        },
        {
            "category": "reasoning",
            "messages": [
                {
                    "role": "user",
                    "content": "List three common causes of MUSA or CUDA Graph capture failures in PyTorch inference servers and how to avoid each.",
                }
            ],
        },
    ]

    # Variation topics to guarantee distinct prompts across 48 records
    code_tasks = [
        ("binary search lower_bound", "O(log n)"),
        ("merge k sorted lists using heapq", "O(N log k)"),
        ("topological sort with Kahn's algorithm", "O(V + E)"),
        ("ring buffer queue with fixed capacity", "O(1)"),
        ("prefix-sum 2D range query class", "O(1)"),
        ("disjoint-set union with path compression", "O(alpha(N))"),
        ("quickselect k-th largest element", "expected O(N)"),
        ("sliding window maximum with deque", "O(N)"),
    ]
    math_vals = [(3, 4, 12), (5, 7, 19), (6, 8, 25), (9, 11, 31), (13, 17, 41), (8, 15, 29)]
    cities = ["Beijing", "Shenzhen", "Hangzhou", "Chengdu", "Tokyo", "Singapore", "Paris"]

    def build_dataset(count: int, split_tag: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for idx in range(count):
            base = templates[idx % len(templates)]
            rec = json.loads(json.dumps(base))
            cat = rec["category"]
            if cat == "code" and idx >= len(templates):
                task, comp = code_tasks[idx % len(code_tasks)]
                rec["messages"] = [
                    {
                        "role": "user",
                        "content": f"[{split_tag}#{idx}] Implement {task} in Python with time complexity {comp} and include two edge-case assertions.",
                    }
                ]
            elif cat == "math" and idx >= len(templates):
                a, b, m = math_vals[idx % len(math_vals)]
                rec["messages"] = [
                    {
                        "role": "user",
                        "content": f"[{split_tag}#{idx}] Solve for x: ({a}x + {b}) mod {m} = 1, or compute ({a}^3 + {b}^2) * {m} clearly.",
                    }
                ]
            elif cat == "tools" and idx >= len(templates) and "tools" in rec:
                if rec["tools"][0]["function"]["name"] == "get_weather":
                    city = cities[idx % len(cities)]
                    rec["messages"][0]["content"] = (
                        f"Look up the current forecast for {city} in celsius."
                    )
                else:
                    a, b, m = rng.randint(11, 49), rng.randint(5, 29), rng.randint(17, 99)
                    rec["messages"][0]["content"] = (
                        f"Use run_python_math to evaluate ({a}**3 + {b}**2) % {m}."
                    )
            rows.append(rec)
        return rows

    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"
    for path, rows in ((train_path, build_dataset(num_train, "tr")), (val_path, build_dataset(num_val, "va"))):
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return train_path, val_path


def _apply_template_prompt(
    tokenizer: Any,
    record: dict[str, Any],
    *,
    enable_thinking: bool = False,
) -> tuple[str, Optional[str]]:
    """Format ChatML prompt (+ optional tools). Returns (prompt_text, existing_response_or_None)."""
    msgs = list(record["messages"])
    tools = record.get("tools") or None
    existing_resp = None

    # If last message is assistant (pre-generated distillation text), split prompt vs response
    if msgs and msgs[-1].get("role") == "assistant" and record.get("_split_last_assistant", False):
        existing_resp = msgs[-1].get("content", "")
        msgs = msgs[:-1]

    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
    }
    if tools:
        kwargs["tools"] = tools
    if enable_thinking is not None:
        kwargs["enable_thinking"] = bool(enable_thinking)

    try:
        prompt_text = tokenizer.apply_chat_template(msgs, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        try:
            prompt_text = tokenizer.apply_chat_template(msgs, **kwargs)
        except TypeError:
            kwargs.pop("tools", None)
            prompt_text = tokenizer.apply_chat_template(msgs, **kwargs)

    # Ensure deterministic empty think prefix if thinking is disabled
    if not enable_thinking and "<think>" not in prompt_text[-40:]:
        prompt_text = prompt_text + "<think>\n\n</think>\n\n"
    return prompt_text, existing_resp


HS_BIN_SENTINEL = -987654321.0


def _load_hidden_states_tensor(
    hs_raw: Any,
    expected_len: int,
    hc_dim: int = 10240,
):
    """Load [L, hc_dim] BF16 hidden_states from binary sentinel row or JSON list."""
    import numpy as np
    import torch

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
    elif isinstance(item, dict) and "__bin_bf16__" in item:
        bin_path = str(item["__bin_bf16__"])
        shape = tuple(int(x) for x in item["shape"])
        try:
            arr = np.fromfile(bin_path, dtype=np.uint8)
            hs = torch.from_numpy(arr.copy()).view(torch.bfloat16).view(*shape)
        finally:
            try:
                os.unlink(bin_path)
            except OSError:
                pass
    else:
        hs = torch.tensor(item, dtype=torch.bfloat16)

    if hs.shape != (expected_len, hc_dim):
        raise RuntimeError(f"Expected hc_hidden_states shape ({expected_len}, {hc_dim}), got {tuple(hs.shape)}")
    return hs


def _align_teacher_top_logprobs(
    in_top: Any,
    out_top: Any,
    L: int,
    top_k: int,
    lp_start: int = 0,
):
    """Align SGLang input_top_logprobs[lp_start..L-1] + out_top[0] to full-sequence [L, top_k].

    At index t, teacher_top_ids[t] / teacher_top_logprobs[t] store P_teacher(. | x_{<=t}).
    Since SGLang prepends None at lp_start and aligns in_top[j] to x_{lp_start + j},
    in_top[j] (j >= 1) predicts x_{lp_start + j} from prefix <= lp_start + j - 1 (= t).
    """
    import torch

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
    use_existing_responses: bool,
    http_timeout: float = 300.0,
) -> dict[str, Any]:
    if use_existing_responses and record["messages"] and record["messages"][-1].get("role") == "assistant":
        rec_copy = dict(record)
        rec_copy["_split_last_assistant"] = True
        prompt_text, existing_resp = _apply_template_prompt(
            tokenizer, rec_copy, enable_thinking=enable_thinking
        )
    else:
        prompt_text, existing_resp = _apply_template_prompt(
            tokenizer, record, enable_thinking=enable_thinking
        )

    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)

    if existing_resp is not None:
        resp_ids = tokenizer.encode(existing_resp, add_special_tokens=False)
        if tokenizer.eos_token_id is not None and (not resp_ids or resp_ids[-1] != tokenizer.eos_token_id):
            resp_ids.append(int(tokenizer.eos_token_id))
    else:
        gen_body = {
            "input_ids": prompt_ids,
            "sampling_params": {
                "temperature": float(gen_temperature),
                "top_p": 0.95 if gen_temperature > 0 else 1.0,
                "max_new_tokens": int(max_new_tokens),
                "ignore_eos": False,
            },
            "stream": False,
            "return_logprob": False,
        }
        gen_out = _http_post_json(f"{server_url}/generate", gen_body, timeout=http_timeout)
        resp_ids = list(gen_out["output_ids"])

    full_ids = (prompt_ids + resp_ids)[:max_seq_len]
    prompt_len = min(len(prompt_ids), len(full_ids))
    L = len(full_ids)
    if L < 8 or prompt_len >= L - 2:
        raise RuntimeError(f"Record {idx} too short: L={L}, prompt_len={prompt_len}")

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
    import torch

    idx = int(pass_a_row["idx"])
    full_ids = [int(x) for x in pass_a_row["full_ids"]]
    prompt_len = int(pass_a_row["prompt_len"])
    L = len(full_ids)
    if L < 8 or prompt_len >= L - 2:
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

    in_top = meta.get("input_top_logprobs")
    out_top = meta.get("output_top_logprobs")
    top_ids, top_lps = _align_teacher_top_logprobs(
        in_top, out_top, L, top_k, lp_start=lp_start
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
        hs_raw = meta.get("hidden_states")
        if not hs_raw:
            raise RuntimeError("Server did not return hidden_states; start with --enable-return-hidden-states")
        sample["hc_hidden_states"] = _load_hidden_states_tensor(hs_raw, L, hc_dim=10240)

    return sample


def _extract_single_record(
    *,
    idx: int,
    record: dict[str, Any],
    tokenizer: Any,
    server_url: str,
    max_new_tokens: int,
    max_seq_len: int,
    top_k: int,
    gen_temperature: float,
    enable_thinking: bool,
    use_existing_responses: bool,
    save_hidden_states: str,
    logprob_prompt_tail: bool = True,
    http_timeout: float = 300.0,
) -> dict[str, Any]:
    pass_a_row = _run_pass_a_record(
        idx=idx,
        record=record,
        tokenizer=tokenizer,
        server_url=server_url,
        max_new_tokens=max_new_tokens,
        max_seq_len=max_seq_len,
        gen_temperature=gen_temperature,
        enable_thinking=enable_thinking,
        use_existing_responses=use_existing_responses,
        http_timeout=http_timeout,
    )
    return _run_pass_b_record(
        pass_a_row=pass_a_row,
        server_url=server_url,
        top_k=top_k,
        save_hidden_states=save_hidden_states,
        logprob_prompt_tail=logprob_prompt_tail,
        http_timeout=http_timeout,
    )


def format_disk_budget_report(
    total_tokens: int,
    n_samples: int,
    top_k: int,
    hc_dim: int = 10240,
) -> dict[str, Any]:
    """Compute exact per-token bytes & projected shard sizes for full-scale runs."""
    # Exact payload per token:
    # - input_ids (int32): 4 B
    # - teacher_top_ids (int32 * K) + teacher_top_logprobs (fp16 * K): (4 + 2) * K B
    # - hc_hidden_states (bf16 * 10240): 20480 B
    bytes_tok_no_hc = 4 + 6 * top_k
    bytes_tok_full_hc = bytes_tok_no_hc + 2 * hc_dim
    gib = float(1024**3)
    tib = float(1024**4)

    projections = {}
    for n_req in (1000, 10000, 50000, 100000):
        for avg_len in (1024, 2048):
            toks = n_req * avg_len
            projections[f"N={n_req}_L={avg_len}"] = {
                "tokens": toks,
                "tokens_topK_only_GiB": round(toks * bytes_tok_no_hc / gib, 2),
                "full_bf16_hc_GiB": round(toks * bytes_tok_full_hc / gib, 2),
                "full_bf16_hc_TiB": round(toks * bytes_tok_full_hc / tib, 3),
            }

    return {
        "observed_samples": n_samples,
        "observed_tokens": total_tokens,
        "mean_seq_len": round(total_tokens / max(n_samples, 1), 1),
        "bytes_per_token_topK_only": bytes_tok_no_hc,
        "bytes_per_token_full_bf16_hc": bytes_tok_full_hc,
        "observed_topK_only_MiB": round(total_tokens * bytes_tok_no_hc / (1024**2), 2),
        "observed_full_bf16_hc_MiB": round(total_tokens * bytes_tok_full_hc / (1024**2), 2),
        "projections": projections,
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
                    obj = json.loads(line)
                    seen_idx.add(int(obj["idx"]))
                except Exception:
                    continue
        indexed_records = [(i, rec) for i, rec in indexed_records if i not in seen_idx]

    t0 = time.perf_counter()
    errors: list[str] = []
    n_todo = len(indexed_records)
    n_ok = 0
    done_cnt = 0
    log_step = 50 if n_todo < 2000 else 200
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
            use_existing_responses=args.use_existing_responses,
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
                            if n_ok % 25 == 0:
                                out_f.flush()
                    while len(in_flight) < max_in_flight and _submit_next(pool):
                        pass
                    if done_cnt % log_step == 0 or done_cnt == n_todo:
                        elapsed = max(time.perf_counter() - t0, 1e-6)
                        rate = done_cnt / elapsed
                        eta_s = (n_todo - done_cnt) / max(rate, 1e-6)
                        print(
                            f"[step1 pass_a r={args.shard_rank}/{args.shard_world}] "
                            f"progress={done_cnt}/{n_todo} ok={n_ok} err={len(errors)} "
                            f"rate={rate:.2f}/s eta={eta_s:.1f}s skipped_resume={len(seen_idx)}",
                            flush=True,
                        )
    finally:
        out_f.flush()
        out_f.close()
        try:
            os.chmod(str(pass_a_path), 0o644)
        except OSError:
            pass

    elapsed_s = round(time.perf_counter() - t0, 2)
    print(
        f"[step1 pass_a r={args.shard_rank}] finished ok={n_ok}/{n_todo} "
        f"(resumed={len(seen_idx)}) err={len(errors)} in {elapsed_s}s -> {pass_a_path}",
        flush=True,
    )
    return {
        "stage": "pass_a",
        "shard_rank": args.shard_rank,
        "shard_world": args.shard_world,
        "n_resumed": len(seen_idx),
        "n_ok": n_ok,
        "n_errors": len(errors),
        "errors_sample": errors[:5],
        "elapsed_s": elapsed_s,
        "pass_a_jsonl": str(pass_a_path),
    }


def _scan_existing_shards(out_dir: pathlib.Path, shard_prefix: str) -> tuple[set[int], int]:
    import torch

    seen_idx: set[int] = set()
    max_num = -1
    for sp in sorted(out_dir.glob(f"{shard_prefix}*.pt")):
        m = re.search(r"(\d+)\.pt$", sp.name)
        if m:
            max_num = max(max_num, int(m.group(1)))
        payload = torch.load(str(sp), map_location="cpu")
        for item in payload.get("samples", []):
            if "idx" in item:
                seen_idx.add(int(item["idx"]))
    return seen_idx, max_num + 1


def _run_pass_b_stage(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    server_urls = [u.strip().rstrip("/") for u in str(args.server_url).split(",") if u.strip()]
    if not server_urls:
        raise ValueError(f"Empty --server-url: {args.server_url!r}")

    pass_a_path = pathlib.Path(args.pass_a_jsonl)
    rows: list[dict[str, Any]] = []
    with pass_a_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if (int(obj["idx"]) % args.shard_world) == args.shard_rank:
                rows.append(obj)
    if args.max_samples is not None:
        rows = rows[: args.max_samples]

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
    bytes_per_tok = (
        4 + 6 * args.top_k + (2 * 10240 if args.save_hidden_states == "full" else 0)
    )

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
                    "save_hidden_states": args.save_hidden_states,
                    "n_samples": len(cur_shard),
                    "shard_rank": args.shard_rank,
                    "shard_world": args.shard_world,
                },
            },
            str(sp),
        )
        try:
            os.chmod(str(sp), 0o644)
        except OSError:
            pass
        shard_paths.append(str(sp))
        shard_idx += 1
        cur_shard = []
        cur_bytes = 0

    log_step = 50 if n_todo < 2000 else 200
    max_in_flight = max(args.concurrency * 2, 16)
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
            logprob_prompt_tail=bool(args.logprob_prompt_tail),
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
                        f"[step1 pass_b r={args.shard_rank}/{args.shard_world}] "
                        f"progress={done_cnt}/{n_todo} ok={n_extracted} err={len(errors)} "
                        f"rate={rate:.2f}/s eta={eta_s:.1f}s shards={len(shard_paths)}",
                        flush=True,
                    )

    _flush_shard()
    if n_extracted == 0 and not existing_shards:
        raise RuntimeError(f"Zero valid samples extracted! Errors: {errors[:5]}")

    budget = format_disk_budget_report(tot_tokens, max(n_extracted, 1), args.top_k)
    manifest = {
        "stage": "pass_b",
        "pass_a_jsonl": str(args.pass_a_jsonl),
        "shard_rank": args.shard_rank,
        "shard_world": args.shard_world,
        "server_urls": server_urls,
        "n_resumed": len(seen_idx),
        "n_extracted": n_extracted,
        "n_errors": len(errors),
        "errors_sample": errors[:5],
        "top_k": args.top_k,
        "logprob_prompt_tail": bool(args.logprob_prompt_tail),
        "save_hidden_states": args.save_hidden_states,
        "shards": shard_paths,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "disk_budget": budget,
    }
    mf_name = f"manifest_r{args.shard_rank}.json" if args.shard_world > 1 else "manifest.json"
    manifest_p = out_dir / mf_name
    manifest_p.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    try:
        os.chmod(str(manifest_p), 0o644)
    except OSError:
        pass
    print(
        f"[step1 pass_b r={args.shard_rank}] extracted {n_extracted}/{n_todo} "
        f"(resumed={len(seen_idx)}) ({tot_tokens} tok) -> {len(shard_paths)} shards in {manifest['elapsed_s']}s",
        flush=True,
    )
    return manifest


def extract_dataset(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from transformers import AutoTokenizer

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, trust_remote_code=True)

    server_urls = [u.strip().rstrip("/") for u in str(args.server_url).split(",") if u.strip()]
    if not server_urls:
        raise ValueError(f"Empty --server-url: {args.server_url!r}")

    records = []
    with pathlib.Path(args.input_jsonl).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if args.max_samples is not None:
        records = records[: args.max_samples]

    t0 = time.perf_counter()
    errors: list[str] = []
    n_total = len(records)
    n_extracted = 0
    done_cnt = 0

    max_shard_bytes = int(args.max_shard_gb * (1024**3))
    shard_paths: list[str] = []
    cur_shard: list[dict[str, Any]] = []
    cur_bytes = 0
    shard_idx = 0
    tot_tokens = 0
    bytes_per_tok = (
        4 + 6 * args.top_k + (2 * 10240 if args.save_hidden_states == "full" else 0)
    )

    def _flush_shard() -> None:
        nonlocal cur_shard, cur_bytes, shard_idx
        if not cur_shard:
            return
        sp = out_dir / f"shard_{shard_idx:05d}.pt"
        torch.save(
            {
                "samples": cur_shard,
                "meta": {
                    "top_k": args.top_k,
                    "save_hidden_states": args.save_hidden_states,
                    "n_samples": len(cur_shard),
                },
            },
            str(sp),
        )
        try:
            os.chmod(str(sp), 0o644)
        except OSError:
            pass
        shard_paths.append(str(sp))
        shard_idx += 1
        cur_shard = []
        cur_bytes = 0

    max_in_flight = max(args.concurrency * 2, 16)
    rec_iter = enumerate(records)
    in_flight: dict[Any, int] = {}

    def _submit_next(pool: ThreadPoolExecutor) -> bool:
        try:
            i, rec = next(rec_iter)
        except StopIteration:
            return False
        srv = server_urls[i % len(server_urls)]
        fut = pool.submit(
            _extract_single_record,
            idx=i,
            record=rec,
            tokenizer=tokenizer,
            server_url=srv,
            max_new_tokens=args.max_new_tokens,
            max_seq_len=args.max_seq_len,
            top_k=args.top_k,
            gen_temperature=args.gen_temperature,
            enable_thinking=args.enable_thinking,
            use_existing_responses=args.use_existing_responses,
            save_hidden_states=args.save_hidden_states,
            logprob_prompt_tail=bool(args.logprob_prompt_tail),
            http_timeout=args.http_timeout,
        )
        in_flight[fut] = i
        return True

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        while len(in_flight) < max_in_flight and _submit_next(pool):
            pass
        while in_flight:
            done_futs, _ = wait(list(in_flight.keys()), return_when=FIRST_COMPLETED)
            for fut in done_futs:
                i = in_flight.pop(fut)
                done_cnt += 1
                try:
                    sample = fut.result()
                except Exception as e:
                    errors.append(f"idx={i}: {e}")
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
                if done_cnt % 50 == 0 or done_cnt == n_total:
                    elapsed = max(time.perf_counter() - t0, 1e-6)
                    rate = done_cnt / elapsed
                    eta_s = (n_total - done_cnt) / max(rate, 1e-6)
                    print(
                        f"[step1] progress={done_cnt}/{n_total} ok={n_extracted} err={len(errors)} "
                        f"rate={rate:.2f}/s eta={eta_s:.1f}s shards={len(shard_paths)}",
                        flush=True,
                    )

    _flush_shard()
    if n_extracted == 0:
        raise RuntimeError(f"Zero valid samples extracted! Errors: {errors[:5]}")

    budget = format_disk_budget_report(tot_tokens, n_extracted, args.top_k)
    manifest = {
        "input_jsonl": str(args.input_jsonl),
        "server_urls": server_urls,
        "n_input": n_total,
        "n_extracted": n_extracted,
        "n_errors": len(errors),
        "errors_sample": errors[:5],
        "top_k": args.top_k,
        "save_hidden_states": args.save_hidden_states,
        "shards": shard_paths,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "disk_budget": budget,
    }
    manifest_p = out_dir / "manifest.json"
    manifest_p.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    try:
        os.chmod(str(manifest_p), 0o644)
    except OSError:
        pass
    print(
        f"[step1_extract_teacher] extracted {n_extracted}/{n_total} samples "
        f"({tot_tokens} tokens) into {len(shard_paths)} shard(s) across {len(server_urls)} server(s) "
        f"in {manifest['elapsed_s']}s\n"
        f"  Disk budget report:\n{json.dumps(budget, indent=2)}",
        flush=True,
    )
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--create-smoke-data", type=pathlib.Path, default=None)
    ap.add_argument("--num-train", type=int, default=40)
    ap.add_argument("--num-val", type=int, default=8)
    ap.add_argument("--input-jsonl", type=pathlib.Path, default=None)
    ap.add_argument("--out-dir", type=pathlib.Path, default=None)
    ap.add_argument("--stage", choices=["both", "pass_a", "pass_b"], default="both")
    ap.add_argument("--pass-a-jsonl", type=pathlib.Path, default=None)
    ap.add_argument("--shard-rank", type=int, default=0)
    ap.add_argument("--shard-world", type=int, default=1)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--logprob-prompt-tail", type=int, default=1)
    ap.add_argument("--http-timeout", type=float, default=300.0)
    ap.add_argument("--server-url", default="http://127.0.0.1:31004")
    ap.add_argument(
        "--tokenizer-path",
        default="/data/models/Qwen/Qwen3.8-Flash-Next-MXFP4-FP8-MTP-MXFP4",
    )
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--max-seq-len", type=int, default=512)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--gen-temperature", type=float, default=0.0)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--use-existing-responses", action="store_true")
    ap.add_argument(
        "--save-hidden-states", choices=["full", "none"], default="full"
    )
    ap.add_argument("--max-shard-gb", type=float, default=2.0)
    ap.add_argument("--samples-per-shard", type=int, default=512)
    ap.add_argument("--concurrency", type=int, default=4)
    args = ap.parse_args()

    if args.create_smoke_data is not None:
        tr, va = create_smoke_datasets(
            args.create_smoke_data, num_train=args.num_train, num_val=args.num_val
        )
        print(f"Created smoke datasets: train={tr} ({args.num_train}), val={va} ({args.num_val})")
        if args.input_jsonl is None and args.stage == "both":
            return 0

    if args.stage == "pass_a":
        if args.input_jsonl is None or args.pass_a_jsonl is None:
            raise SystemExit("--input-jsonl and --pass-a-jsonl are required for --stage pass_a")
        _run_pass_a_stage(args)
        return 0
    if args.stage == "pass_b":
        if args.pass_a_jsonl is None or args.out_dir is None:
            raise SystemExit("--pass-a-jsonl and --out-dir are required for --stage pass_b")
        _run_pass_b_stage(args)
        return 0

    if args.input_jsonl is None or args.out_dir is None:
        raise SystemExit("--input-jsonl and --out-dir are required unless --create-smoke-data only")

    extract_dataset(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
