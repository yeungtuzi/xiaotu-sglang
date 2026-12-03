#!/usr/bin/env python3
"""bench_and_profile.py — End-to-end A100 benchmark, regression suite, and GPU0 op profiler.

Usage examples (on A100 server with NO_PROXY=127.0.0.1,localhost):
  # Functional + API regression check against :8700
  python3 a100/bench_and_profile.py serve --port 8700 --suite accuracy

  # Cold Prefill (1K/4K/8K/16K, cached_tokens==0) + Decode (BS=1, 4, 256 tokens)
  python3 a100/bench_and_profile.py serve --port 8700 --suite bench --out-json bench_baseline.json

  # Smoke check against unauth GPU0 :18700
  python3 a100/bench_and_profile.py serve --port 18700 --no-auth --suite smoke
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
import uuid
from typing import Any, Dict, List, Optional, Tuple

A100_BF16_TC_TFLOPS = 312.0
A100_HBM_GBS = 1555.0
A100_PCIE4_X16_GBS = 26.8


def _read_api_key(key_file: Optional[str]) -> Optional[str]:
    if not key_file:
        return None
    p = os.path.expanduser(key_file)
    if not os.path.isfile(p):
        raise FileNotFoundError(f"Missing API key file: {p}")
    with open(p, "r", encoding="utf-8") as f:
        key = f.read().strip()
    if not key:
        raise ValueError(f"Empty API key file: {p}")
    return key


def _opener() -> urllib.request.OpenerDirector:
    # Always bypass HTTP proxies when talking to loopback SGLang endpoints.
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _http_get(url: str, headers: Optional[Dict[str, str]] = None, timeout: float = 15.0) -> Tuple[int, str]:
    req = urllib.request.Request(url, headers=headers or {}, method="GET")
    opener = _opener()
    try:
        with opener.open(req, timeout=timeout) as resp:
            return int(resp.status), resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        return int(e.code), e.read().decode("utf-8", errors="replace")


def _chat_completion(
    base_url: str,
    api_key: Optional[str],
    payload: Dict[str, Any],
    timeout: float = 600.0,
) -> Dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(f"{base_url}/v1/chat/completions", data=data, headers=headers, method="POST")
    opener = _opener()
    t0 = time.perf_counter()
    if not payload.get("stream", False):
        with opener.open(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        t1 = time.perf_counter()
        body["_timing"] = {"ttft_s": t1 - t0, "total_s": t1 - t0}
        return body

    content_parts: List[str] = []
    reasoning_parts: List[str] = []
    usage: Dict[str, Any] = {}
    t_first: Optional[float] = None
    chunks = 0
    with opener.open(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            item = line[5:].strip()
            if item == "[DONE]":
                break
            obj = json.loads(item)
            chunks += 1
            if "usage" in obj and obj["usage"]:
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content")
                r = delta.get("reasoning_content")
                if c:
                    content_parts.append(c)
                    if t_first is None:
                        t_first = time.perf_counter()
                if r:
                    reasoning_parts.append(r)
                    if t_first is None:
                        t_first = time.perf_counter()
    t1 = time.perf_counter()
    if t_first is None:
        t_first = t1
    return {
        "choices": [
            {
                "message": {
                    "content": "".join(content_parts),
                    "reasoning_content": "".join(reasoning_parts),
                }
            }
        ],
        "usage": usage,
        "_timing": {
            "ttft_s": t_first - t0,
            "decode_s": max(0.0, t1 - t_first),
            "total_s": t1 - t0,
            "chunks": chunks,
        },
    }


def _check_text_clean(txt: str) -> None:
    if not txt or not txt.strip():
        raise AssertionError("Empty model response text")
    for bad in ("NaN", "\ufffd\ufffd\ufffd"):
        if bad in txt:
            raise AssertionError(f"Corrupted token marker {bad!r} in output: {txt[:120]!r}")


def _run_smoke_and_accuracy(
    base_url: str,
    model: str,
    api_key: Optional[str],
    expect_auth: bool,
    full_suite: bool,
) -> Dict[str, Any]:
    results: Dict[str, Any] = {}
    code, body = _http_get(f"{base_url}/health")
    if code != 200:
        raise AssertionError(f"GET /health expected 200, got {code}: {body}")
    results["health_code"] = code

    if expect_auth:
        code_unauth, _ = _http_get(f"{base_url}/v1/models")
        if code_unauth != 401:
            raise AssertionError(f"Unauthenticated GET /v1/models expected 401, got {code_unauth}")
        results["unauth_models_code"] = code_unauth

    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    code_models, models_body = _http_get(f"{base_url}/v1/models", headers=headers)
    if code_models != 200:
        raise AssertionError(f"Authenticated GET /v1/models expected 200, got {code_models}: {models_body}")
    models_json = json.loads(models_body)
    model_ids = [m["id"] for m in models_json.get("data", [])]
    if model not in model_ids:
        raise AssertionError(f"Model {model!r} missing from /v1/models: {model_ids}")
    results["models"] = model_ids

    # 1. Factual QA + reasoning check
    r_fact = _chat_completion(
        base_url,
        api_key,
        {
            "model": model,
            "messages": [
                {"role": "user", "content": "What is the capital of France? Answer concisely."}
            ],
            "max_tokens": 128,
            "temperature": 0.0,
            "stream": False,
        },
    )
    msg_fact = r_fact["choices"][0]["message"]
    _check_text_clean(msg_fact.get("content", ""))
    if "Paris" not in msg_fact["content"]:
        raise AssertionError(f"Factual QA failed: {msg_fact}")
    results["factual_ok"] = True
    results["reasoning_present"] = bool(msg_fact.get("reasoning_content"))

    # 2. Math check (with higher max_tokens so reasoning models finish answer)
    r_math = _chat_completion(
        base_url,
        api_key,
        {
            "model": model,
            "messages": [
                {"role": "user", "content": "Compute 23 * 47 + 19. Reply with the final integer."}
            ],
            "max_tokens": 512,
            "temperature": 0.0,
            "stream": False,
        },
    )
    msg_math = r_math["choices"][0]["message"]
    _check_text_clean(msg_math.get("content", ""))
    if "1100" not in msg_math["content"]:
        raise AssertionError(f"Math QA failed (expected 1100): {msg_math}")
    results["math_ok"] = True

    # 3. Code generation check
    r_code = _chat_completion(
        base_url,
        api_key,
        {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": "Write a concise Python function `def fib(n):` returning the n-th Fibonacci number iteratively.",
                }
            ],
            "max_tokens": 512,
            "temperature": 0.0,
            "stream": False,
        },
    )
    code_txt = r_code["choices"][0]["message"].get("content", "")
    _check_text_clean(code_txt)
    if "def fib" not in code_txt:
        raise AssertionError(f"Code check failed: {code_txt}")
    results["code_ok"] = True

    # 4. SSE Streaming check
    r_stream = _chat_completion(
        base_url,
        api_key,
        {
            "model": model,
            "messages": [{"role": "user", "content": "Count from 1 to 5 separated by commas."}],
            "max_tokens": 256,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )
    stream_msg = r_stream["choices"][0]["message"]
    full_s = (stream_msg.get("reasoning_content") or "") + (stream_msg.get("content") or "")
    _check_text_clean(full_s)
    results["stream_ok"] = r_stream["_timing"]["chunks"] >= 2

    # 5. Tool call check (full suite)
    if full_suite:
        r_tool = _chat_completion(
            base_url,
            api_key,
            {
                "model": model,
                "messages": [{"role": "user", "content": "What is the current weather in Tokyo?"}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "description": "Get weather for a city.",
                            "parameters": {
                                "type": "object",
                                "properties": {"city": {"type": "string"}},
                                "required": ["city"],
                            },
                        },
                    }
                ],
                "tool_choice": "auto",
                "max_tokens": 512,
                "temperature": 0.0,
                "stream": False,
            },
        )
        tmsg = r_tool["choices"][0]["message"]
        results["tool_call_ok"] = bool(tmsg.get("tool_calls")) or ("get_weather" in json.dumps(tmsg))
    return results


def _make_cold_prompt(target_tokens: int) -> str:
    # ~1.05 tokens per short numbered word ensures exact zero-cache prompt near target length.
    uid = uuid.uuid4().hex
    header = (
        f"Unique session nonce {uid}. Read the unique telemetry ledger below and summarize "
        f"the final code in one sentence without repeating the ledger.\n"
    )
    # Mix UUID fragments + varied words so tokenizer stays consistent and prefix cache never hits.
    vocab = [
        "amber", "bravo", "cobalt", "delta", "ember", "flint", "grove", "hazel",
        "ivory", "jasper", "kelp", "lumen", "maple", "noble", "onyx", "prism",
        "quartz", "raven", "sable", "topaz", "umbra", "vivid", "willow", "xenon",
    ]
    lines = []
    # Empirically ~2 tokens per "k=v " pair -> allocate target_tokens words roughly.
    n_words = max(64, int(target_tokens * 0.92))
    seed_i = int(uid[:8], 16)
    for idx in range(n_words):
        w = vocab[(seed_i + idx * 17) % len(vocab)]
        if idx % 32 == 0:
            lines.append(f"\n[{uid[:6]}-{idx}]")
        lines.append(w)
    return header + " ".join(lines)


def _calibrate_cold_prompt(
    base_url: str,
    api_key: Optional[str],
    model: str,
    target_tokens: int,
) -> str:
    # Build once cleanly to land within +-8% of target_tokens using 1 fast probe if needed.
    prompt = _make_cold_prompt(target_tokens)
    resp = _chat_completion(
        base_url,
        api_key,
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 1,
            "temperature": 0.0,
            "stream": False,
        },
    )
    ptoks = int(resp.get("usage", {}).get("prompt_tokens", target_tokens))
    if ptoks > 0 and abs(ptoks - target_tokens) > target_tokens * 0.12:
        ratio = target_tokens / float(ptoks)
        n_words = max(64, int(target_tokens * 0.92 * ratio))
        uid = uuid.uuid4().hex
        vocab = [
            "amber", "bravo", "cobalt", "delta", "ember", "flint", "grove", "hazel",
            "ivory", "jasper", "kelp", "lumen", "maple", "noble", "onyx", "prism",
            "quartz", "raven", "sable", "topaz", "umbra", "vivid", "willow", "xenon",
        ]
        seed_i = int(uid[:8], 16)
        lines = [f"Unique session nonce {uid}. Respond with final checksum only.\n"]
        for idx in range(n_words):
            if idx % 32 == 0:
                lines.append(f"[{uid[:6]}-{idx}]")
            lines.append(vocab[(seed_i + idx * 17) % len(vocab)])
        prompt = " ".join(lines)
    else:
        # Regenerate with a brand-new nonce at same scale so prefix cache is strictly 0.
        prompt = prompt.replace(prompt[21:53], uuid.uuid4().hex, 1)
    return prompt


def _run_prefill_bench(
    base_url: str,
    api_key: Optional[str],
    model: str,
    lengths: List[int],
    trials: int = 2,
) -> List[Dict[str, Any]]:
    rows = []
    # Warm up router/JIT before timing cold prefills.
    _chat_completion(
        base_url,
        api_key,
        {
            "model": model,
            "messages": [{"role": "user", "content": f"Warmup {uuid.uuid4().hex}"}],
            "max_tokens": 4,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )

    for length in lengths:
        trial_stats = []
        for _ in range(trials):
            prompt = _calibrate_cold_prompt(base_url, api_key, model, length)
            # Ensure calibration prompt prefix itself cannot hit cache (fresh head nonce).
            uid = uuid.uuid4().hex
            prompt = f"ColdRun-{uid} " + prompt
            resp = _chat_completion(
                base_url,
                api_key,
                {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 16,
                    "temperature": 0.0,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
            )
            usage = resp.get("usage") or {}
            ptoks = int(usage.get("prompt_tokens", length))
            ctoks = int(usage.get("completion_tokens", 0))
            cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
            if cached != 0:
                raise AssertionError(f"Expected cached_tokens==0 on cold prefill, got {cached}")
            ttft_s = max(1e-6, float(resp["_timing"]["ttft_s"]))
            trial_stats.append(
                {
                    "prompt_tokens": ptoks,
                    "completion_tokens": ctoks,
                    "cached_tokens": cached,
                    "ttft_ms": ttft_s * 1000.0,
                    "prefill_tok_per_s": ptoks / ttft_s,
                    "total_ms": resp["_timing"]["total_s"] * 1000.0,
                }
            )
        rows.append(
            {
                "target_len": length,
                "prompt_tokens": int(statistics.median(r["prompt_tokens"] for r in trial_stats)),
                "cached_tokens": max(r["cached_tokens"] for r in trial_stats),
                "ttft_ms": round(statistics.median(r["ttft_ms"] for r in trial_stats), 2),
                "prefill_tok_per_s": round(
                    statistics.median(r["prefill_tok_per_s"] for r in trial_stats), 2
                ),
                "trials": trial_stats,
            }
        )
    return rows


def _run_decode_bench(
    base_url: str,
    api_key: Optional[str],
    model: str,
    batch_sizes: List[int],
    max_tokens: int = 256,
) -> List[Dict[str, Any]]:
    rows = []
    for bs in batch_sizes:
        prompts = [
            f"Run {uuid.uuid4().hex}: Write a detailed technical explanation of PCIe 4.0 DMA ring buffers and NUMA memory affinity (#{i})."
            for i in range(bs)
        ]

        def _one(p: str) -> Dict[str, Any]:
            return _chat_completion(
                base_url,
                api_key,
                {
                    "model": model,
                    "messages": [{"role": "user", "content": p}],
                    "max_tokens": max_tokens,
                    "temperature": 0.0,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
            )

        t_wall0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=bs) as ex:
            resps = list(ex.map(_one, prompts))
        t_wall = time.perf_counter() - t_wall0

        comp_list = []
        tpot_list = []
        stream_tps_list = []
        ttft_list = []
        for r in resps:
            msg = r["choices"][0]["message"]
            txt = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
            _check_text_clean(txt)
            usage = r.get("usage") or {}
            ctoks = int(usage.get("completion_tokens", 0))
            dec_s = max(1e-6, float(r["_timing"]["decode_s"]))
            ttft_list.append(r["_timing"]["ttft_s"] * 1000.0)
            comp_list.append(ctoks)
            if ctoks > 1:
                tpot_ms = (dec_s * 1000.0) / (ctoks - 1)
                tpot_list.append(tpot_ms)
                stream_tps_list.append((ctoks - 1) / dec_s)
        total_comp = sum(comp_list)
        max_dec_s = max(float(r["_timing"]["decode_s"]) for r in resps)
        rows.append(
            {
                "bs": bs,
                "max_tokens": max_tokens,
                "total_completion_tokens": total_comp,
                "ttft_ms_median": round(statistics.median(ttft_list), 2),
                "tpot_ms_median": round(statistics.median(tpot_list), 3) if tpot_list else None,
                "per_stream_tok_per_s": round(statistics.median(stream_tps_list), 2)
                if stream_tps_list
                else None,
                "agg_decode_tok_per_s": round(
                    sum(max(0, c - 1) for c in comp_list) / max(1e-6, max_dec_s), 2
                ),
                "wall_tok_per_s": round(total_comp / max(1e-6, t_wall), 2),
            }
        )
    return rows


def _cuda_bench_ms(fn, warmup: int = 5, iters: int = 25) -> float:
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    evs = []
    for _ in range(iters):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        evs.append((e0, e1))
    torch.cuda.synchronize()
    ts = sorted(e0.elapsed_time(e1) for e0, e1 in evs)
    return float(ts[len(ts) // 2])


def _run_profile_gpu0() -> Dict[str, Any]:
    from types import SimpleNamespace
    import torch

    from sglang.kernels.ops.attention.sm80_sparse_mla import (
        flash_mla_sparse_fwd_sm80,
        flash_mla_with_kvcache_sm80,
    )
    from sglang.srt.layers.moe import cuda_hybrid_moe as chm
    from sglang.srt.layers.moe import sm80_mxfp4_ops as sm80
    from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import fused_marlin_moe
    from sglang.srt.layers.quantization.marlin_utils_fp4 import (
        prepare_moe_mxfp4_layer_for_marlin,
    )
    from sglang.srt.layers.quantization.marlin_utils_fp8 import (
        apply_fp8_marlin_linear,
        prepare_fp8_layer_for_marlin,
    )

    dev = torch.device("cuda:0")
    torch.manual_seed(0)
    out: Dict[str, Any] = {
        "gpu_name": torch.cuda.get_device_name(dev),
        "ceilings": {
            "bf16_tc_tflops": A100_BF16_TC_TFLOPS,
            "hbm2_gbs": A100_HBM_GBS,
            "pcie4_x16_gbs": A100_PCIE4_X16_GBS,
        },
        "sparse_mla": {},
        "fp8_marlin_linear": {},
        "mxfp4_smallm": {},
        "mxfp4_largem_tc_vs_triton": {},
        "pcie4_x8_gpu0_dma": {},
    }

    # 1. SM80 Sparse MLA Decode & Prefill
    page_size = 256
    bytes_per_page = ((page_size * 584 + 575) // 576) * 576
    num_pages = 32
    raw_cache = torch.randint(0, 120, (num_pages, bytes_per_page), dtype=torch.uint8, device=dev)
    k_cache_view = (
        raw_cache[:, : page_size * 584]
        .as_strided((num_pages, page_size, 1, 584), (bytes_per_page, 584, 584, 1))
        .view(torch.float8_e4m3fn)
    )
    all_locs = torch.arange(num_pages * page_size, dtype=torch.int32, device=dev)
    H_mla = 32
    sink = torch.zeros((H_mla,), dtype=torch.float32, device=dev)
    sm_scale = 512.0 ** -0.5

    for B, topk in ((1, 2048), (4, 2048)):
        q = torch.randn((B, 1, H_mla, 512), dtype=torch.bfloat16, device=dev)
        idx = all_locs[torch.randint(0, num_pages * page_size, (B, 1, topk), device=dev)]
        tlen = torch.full((B,), topk, dtype=torch.int32, device=dev)
        g = torch.cuda.CUDAGraph()
        _ = flash_mla_with_kvcache_sm80(q, k_cache_view, 512, softmax_scale=sm_scale, indices=idx, topk_length=tlen, attn_sink=sink)
        with torch.cuda.graph(g):
            _ = flash_mla_with_kvcache_sm80(q, k_cache_view, 512, softmax_scale=sm_scale, indices=idx, topk_length=tlen, attn_sink=sink)
        ms = _cuda_bench_ms(lambda: g.replay(), warmup=5, iters=30)
        eff_bytes = B * topk * 584.0
        gbs = eff_bytes / (ms * 1e6)
        out["sparse_mla"][f"decode_B{B}_topk{topk}"] = {
            "ms": round(ms, 4),
            "us": round(ms * 1000.0, 1),
            "hbm_gbs": round(gbs, 2),
            "pct_hbm_ceiling": round(100.0 * gbs / A100_HBM_GBS, 2),
        }

    for T, topk in ((512, 512), (2048, 512)):
        N_kv = 4096
        q_p = torch.randn((T, H_mla, 512), dtype=torch.bfloat16, device=dev)
        kv_p = torch.randn((N_kv, 1, 512), dtype=torch.bfloat16, device=dev)
        idx_p = torch.randint(0, N_kv, (T, 1, topk), dtype=torch.int32, device=dev)
        tlen_p = torch.full((T,), topk, dtype=torch.int32, device=dev)
        ms = _cuda_bench_ms(
            lambda: flash_mla_sparse_fwd_sm80(q_p, kv_p, idx_p, sm_scale=sm_scale, d_v=512, attn_sink=sink, topk_length=tlen_p),
            warmup=4,
            iters=15,
        )
        tflops = (4.0 * T * H_mla * topk * 512.0) / (ms * 1e9)
        out["sparse_mla"][f"prefill_T{T}_topk{topk}"] = {
            "ms": round(ms, 4),
            "tflops": round(tflops, 2),
            "pct_tc_ceiling": round(100.0 * tflops / A100_BF16_TC_TFLOPS, 2),
        }
    del raw_cache, k_cache_view, q, idx, tlen, q_p, kv_p, idx_p, tlen_p
    torch.cuda.empty_cache()

    # 2. Representative DS41F FP8 Marlin Linear GEMMs (block-32 UE8M0)
    for tag, N_dim, K_dim in (("q_a_proj_5120x1280", 1280, 5120), ("shared_gu_5120x2304", 2304, 5120)):
        w_u8 = torch.randint(0, 120, (N_dim, K_dim), dtype=torch.uint8, device=dev)
        s_f32 = (torch.randint(120, 129, (N_dim // 32, K_dim // 32), dtype=torch.int32, device=dev) << 23).view(torch.float32)
        mod = SimpleNamespace(
            input_size_per_partition=K_dim,
            output_size_per_partition=N_dim,
            weight_block_size=[32, 32],
            orig_dtype=torch.bfloat16,
            weight=torch.nn.Parameter(w_u8.view(torch.float8_e4m3fn), requires_grad=False),
            weight_scale_inv=torch.nn.Parameter(s_f32, requires_grad=False),
        )
        prepare_fp8_layer_for_marlin(mod, size_k_first=False)
        for T in (1, 4, 512, 2048):
            x_lin = torch.randn((T, K_dim), dtype=torch.bfloat16, device=dev)
            ms = _cuda_bench_ms(
                lambda: apply_fp8_marlin_linear(
                    x_lin, mod.weight, mod.weight_scale, mod.workspace, N_dim, K_dim, None
                ),
                warmup=5,
                iters=25,
            )
            flops = 2.0 * T * N_dim * K_dim
            tflops = flops / (ms * 1e9)
            bytes_rw = N_dim * K_dim + (N_dim * K_dim // 512) + T * (K_dim + N_dim) * 2
            gbs = bytes_rw / (ms * 1e6)
            out["fp8_marlin_linear"][f"{tag}_T{T}"] = {
                "ms": round(ms, 4),
                "tflops": round(tflops, 2),
                "pct_tc_ceiling": round(100.0 * tflops / A100_BF16_TC_TFLOPS, 2),
                "hbm_gbs": round(gbs, 2),
                "pct_hbm_ceiling": round(100.0 * gbs / A100_HBM_GBS, 2),
            }
        del mod, w_u8, s_f32
        torch.cuda.empty_cache()

    # 3. SM80 MXFP4 Small-M (Hot-Pool Decode) vs Marlin MXFP4
    H_m, I_m, E_s, K_s = 5120, 1152, 16, 6
    sm80.prealloc_smallm_scratch(dev, I_m, max_bs=32)
    w13_s = torch.randint(0, 256, (E_s, 2 * I_m, H_m // 2), dtype=torch.uint8, device=dev)
    w2_s = torch.randint(0, 256, (E_s, H_m, I_m // 2), dtype=torch.uint8, device=dev)
    s13_s = torch.randint(120, 128, (E_s, 2 * I_m, H_m // 32), dtype=torch.uint8, device=dev)
    s2_s = torch.randint(120, 128, (E_s, H_m, I_m // 32), dtype=torch.uint8, device=dev)
    e2slot = torch.arange(E_s, dtype=torch.int32, device=dev)

    mar_layer = SimpleNamespace(
        orig_dtype=torch.bfloat16,
        w13_weight=torch.nn.Parameter(w13_s.clone().view(torch.int8), requires_grad=False),
        w2_weight=torch.nn.Parameter(w2_s.clone().view(torch.int8), requires_grad=False),
        w13_weight_scale_inv=torch.nn.Parameter(s13_s.clone().view(torch.float8_e8m0fnu), requires_grad=False),
        w2_weight_scale_inv=torch.nn.Parameter(s2_s.clone().view(torch.float8_e8m0fnu), requires_grad=False),
    )
    prepare_moe_mxfp4_layer_for_marlin(mar_layer)

    for T in (1, 4, 8):
        xm = torch.randn((T, H_m), dtype=torch.bfloat16, device=dev)
        ids = torch.stack([torch.randperm(E_s, device=dev)[:K_s] for _ in range(T)]).to(torch.int32)
        wts = torch.softmax(torch.randn((T, K_s), dtype=torch.float32, device=dev), dim=-1)
        out_f32 = torch.zeros((T, H_m), dtype=torch.float32, device=dev)
        gating = torch.zeros((T, E_s), dtype=torch.float32, device=dev)

        def _sm80_small():
            out_f32.zero_()
            sm80.mxfp4_smallm_moe(xm, w13_s, s13_s, w2_s, s2_s, ids, wts, e2slot, out_f32, 10.0)

        def _marlin():
            return fused_marlin_moe(
                hidden_states=xm,
                w1=mar_layer.w13_weight,
                w2=mar_layer.w2_weight,
                w1_scale=mar_layer.w13_weight_scale,
                w2_scale=mar_layer.w2_weight_scale,
                gating_output=gating,
                topk_weights=wts,
                topk_ids=ids,
                workspace=mar_layer.workspace,
                num_bits=4,
                is_k_full=True,
                inplace=False,
            )

        ms_sm80 = _cuda_bench_ms(_sm80_small, warmup=5, iters=30)
        ms_mar = _cuda_bench_ms(_marlin, warmup=5, iters=30)
        uniq_e = int(torch.unique(ids).numel())
        bytes_per_exp = 2 * I_m * (H_m // 2) + 2 * I_m * (H_m // 32) + H_m * (I_m // 2) + H_m * (I_m // 32)
        gbs_sm80 = (uniq_e * bytes_per_exp) / (ms_sm80 * 1e6)
        out["mxfp4_smallm"][f"T{T}_E{E_s}"] = {
            "unique_experts": uniq_e,
            "sm80_us": round(ms_sm80 * 1000.0, 1),
            "marlin_us": round(ms_mar * 1000.0, 1),
            "speedup": round(ms_mar / max(1e-6, ms_sm80), 2),
            "sm80_hbm_gbs": round(gbs_sm80, 2),
            "pct_hbm_ceiling": round(100.0 * gbs_sm80 / A100_HBM_GBS, 2),
        }
    del w13_s, w2_s, s13_s, s2_s, mar_layer
    torch.cuda.empty_cache()

    # 4. SM80 MXFP4 Large-M TC (Tile-Ring Compute / Hot-Pool Prefill) vs Triton
    Et = 48
    w13_l = torch.randint(0, 256, (Et, 2 * I_m, H_m // 2), dtype=torch.uint8, device=dev)
    w2_l = torch.randint(0, 256, (Et, H_m, I_m // 2), dtype=torch.uint8, device=dev)
    s13_l = torch.randint(120, 128, (Et, 2 * I_m, H_m // 32), dtype=torch.uint8, device=dev)
    s2_l = torch.randint(120, 128, (Et, H_m, I_m // 32), dtype=torch.uint8, device=dev)
    w13_k = w13_l.transpose(1, 2).contiguous()
    s13_k = s13_l.transpose(1, 2).contiguous()
    w2_k = w2_l.transpose(1, 2).contiguous()
    s2_k = s2_l.transpose(1, 2).contiguous()

    for T in (64, 512, 2048):
        xl = torch.randn((T, H_m), dtype=torch.bfloat16, device=dev)
        ids_l = torch.stack([torch.randperm(Et, device=dev)[:K_s] for _ in range(T)]).to(torch.int32)
        wts_l = torch.softmax(torch.randn((T, K_s), dtype=torch.float32, device=dev), dim=-1)
        order = torch.argsort(ids_l.reshape(-1), stable=True)
        tok = (order // K_s).to(torch.int32).contiguous()
        w_s = wts_l.reshape(-1)[order].contiguous()
        counts = torch.bincount(ids_l.reshape(-1), minlength=Et)[:Et]
        seg = torch.empty((Et + 1,), dtype=torch.int32, device=dev)
        seg[0] = 0
        seg[1:] = counts.cumsum(0).to(torch.int32)
        n_rows = int(seg[-1].item())
        max_e = int(counts.max().item())

        inter_tc = torch.empty((n_rows, 2 * I_m), dtype=torch.bfloat16, device=dev)
        act_tc = torch.empty((n_rows, I_m), dtype=torch.bfloat16, device=dev)
        out_tc = torch.zeros((T, H_m), dtype=torch.float32, device=dev)
        inter_tr = torch.empty((n_rows, 2 * I_m), dtype=torch.bfloat16, device=dev)
        out_tr = torch.zeros((T, H_m), dtype=torch.float32, device=dev)

        def _tc():
            out_tc.zero_()
            sm80.mxfp4_grouped_gemm_tc(xl, tok, None, None, seg, w13_l, s13_l, inter_tc, max_e)
            sm80.clamped_swiglu_bf16(inter_tc, act_tc, 10.0)
            sm80.mxfp4_grouped_gemm_tc(act_tc, None, tok, w_s, seg, w2_l, s2_l, out_tc, max_e)

        def _triton():
            out_tr.zero_()
            chm._gate_up_kernel_split[(Et, (2 * I_m + 63) // 64)](
                xl, int(xl.stride(0)), tok, seg, w13_k, int(w13_k.stride(1)),
                s13_k, int(s13_k.stride(1)), inter_tr, int(inter_tr.stride(0)),
                int(w13_k.stride(0)), int(s13_k.stride(0)),
                H=H_m, N_TWO_I=2 * I_m, BM=64, BN=64, BK=64, NS=2, num_warps=4,
            )
            chm._down_kernel_split[(Et, (H_m + 63) // 64)](
                inter_tr, int(inter_tr.stride(0)), tok, w_s, seg, w2_k, int(w2_k.stride(1)),
                s2_k, int(s2_k.stride(1)), out_tr, int(out_tr.stride(0)),
                int(w2_k.stride(0)), int(s2_k.stride(0)),
                H=H_m, I=I_m, BM=64, BH=64, BK=64, NS=2, LIMIT=10.0, num_warps=4,
            )

        ms_tc = _cuda_bench_ms(_tc, warmup=4, iters=15)
        ms_tr = _cuda_bench_ms(_triton, warmup=4, iters=15)
        flops = 2.0 * n_rows * (2 * I_m * H_m + H_m * I_m)
        tflops = flops / (ms_tc * 1e9)
        out["mxfp4_largem_tc_vs_triton"][f"T{T}_Et{Et}"] = {
            "ms_tc": round(ms_tc, 3),
            "ms_triton": round(ms_tr, 3),
            "speedup": round(ms_tr / max(1e-6, ms_tc), 2),
            "tc_tflops": round(tflops, 2),
            "pct_tc_ceiling": round(100.0 * tflops / A100_BF16_TC_TFLOPS, 2),
        }

    # 5. Pinned H2D bandwidth for 48 experts (~430.3 MiB, PCIe4 x8 on GPU0)
    tile_bytes = Et * (2 * I_m * (H_m // 2) + 2 * I_m * (H_m // 32) + H_m * (I_m // 2) + H_m * (I_m // 32))
    h_pin = torch.empty((tile_bytes,), dtype=torch.uint8, pin_memory=True)
    d_buf = torch.empty((tile_bytes,), dtype=torch.uint8, device=dev)
    ms_dma = _cuda_bench_ms(lambda: d_buf.copy_(h_pin, non_blocking=True), warmup=3, iters=10)
    dma_gbs = tile_bytes / (ms_dma * 1e6)
    out["pcie4_x8_gpu0_dma"] = {
        "tile_e": Et,
        "bytes_mib": round(tile_bytes / (1024**2), 2),
        "ms": round(ms_dma, 3),
        "gbs": round(dma_gbs, 2),
        "pct_x8_theoretical_13_4": round(100.0 * dma_gbs / (A100_PCIE4_X16_GBS / 2.0), 2),
    }

    print("PROFILE_GPU0:", json.dumps(out, indent=2, ensure_ascii=False))
    return out


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp_srv = sub.add_parser("serve", help="Benchmark or validate live SGLang endpoint")
    sp_srv.add_argument("--host", default="127.0.0.1")
    sp_srv.add_argument("--port", type=int, default=8700)
    sp_srv.add_argument("--model", default="DeepSeek-V4.1-Flash")
    sp_srv.add_argument("--api-key-file", default="/home/user/lvllm/gateway/upstream.key")
    sp_srv.add_argument("--no-auth", action="store_true")
    sp_srv.add_argument("--suite", choices=["smoke", "accuracy", "bench", "all"], default="all")
    sp_srv.add_argument("--prefill-lens", default="1024,4096,8192,16384")
    sp_srv.add_argument("--prefill-trials", type=int, default=2)
    sp_srv.add_argument("--decode-bs", default="1,4")
    sp_srv.add_argument("--decode-tokens", type=int, default=256)
    sp_srv.add_argument("--out-json", default=None)

    sp_prof = sub.add_parser("profile-gpu0", help="Run non-intrusive CUDA Event op breakdown on GPU0")
    sp_prof.add_argument("--out-json", default=None)

    args = ap.parse_args(argv)
    if args.cmd == "profile-gpu0":
        prof = _run_profile_gpu0()
        if args.out_json:
            os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
            with open(args.out_json, "w", encoding="utf-8") as f:
                json.dump(prof, f, indent=2, ensure_ascii=False)
            print(f"Wrote {args.out_json}")
        return 0

    if args.cmd == "serve":
        base_url = f"http://{args.host}:{args.port}"
        api_key = None if args.no_auth else _read_api_key(args.api_key_file)
        expect_auth = not args.no_auth
        report: Dict[str, Any] = {"endpoint": base_url, "model": args.model}

        if args.suite in ("smoke", "accuracy", "all"):
            acc = _run_smoke_and_accuracy(
                base_url,
                args.model,
                api_key,
                expect_auth=expect_auth,
                full_suite=(args.suite != "smoke"),
            )
            report["accuracy"] = acc
            print("ACCURACY:", json.dumps(acc, ensure_ascii=False))

        if args.suite in ("bench", "all"):
            lens = [int(x) for x in args.prefill_lens.split(",") if x.strip()]
            bss = [int(x) for x in args.decode_bs.split(",") if x.strip()]
            prefill = _run_prefill_bench(
                base_url, api_key, args.model, lens, trials=args.prefill_trials
            )
            decode = _run_decode_bench(
                base_url, api_key, args.model, bss, max_tokens=args.decode_tokens
            )
            report["prefill"] = prefill
            report["decode"] = decode
            print("PREFILL:", json.dumps(prefill, ensure_ascii=False))
            print("DECODE:", json.dumps(decode, ensure_ascii=False))

        if args.out_json:
            os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
            with open(args.out_json, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
            print(f"Wrote {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
