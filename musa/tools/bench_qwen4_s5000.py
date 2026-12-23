#!/usr/bin/env python3
"""Correctness & brief performance benchmark for Qwen4-35B-A3B-NVFP4 on S5000 GPU 4."""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = "http://127.0.0.1:31040"


def post_json(path: str, payload: dict, timeout: float = 180.0) -> dict:
    req = urllib.request.Request(
        f"{BASE}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def stream_chat(messages: list[dict], max_tokens: int, extra: dict | None = None, timeout: float = 180.0) -> dict:
    payload = {
        "model": "Qwen4-35B-A3B-NVFP4",
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if extra:
        payload.update(extra)
    req = urllib.request.Request(
        f"{BASE}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    content = []
    reasoning = []
    usage = None
    finish_reason = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            chunk = json.loads(body)
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if delta.get("reasoning_content"):
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    reasoning.append(delta["reasoning_content"])
                if delta.get("content"):
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    content.append(delta["content"])
                if choices[0].get("finish_reason"):
                    finish_reason = choices[0]["finish_reason"]
    total = time.perf_counter() - t0
    return {
        "ttft": ttft or total,
        "total": total,
        "content": "".join(content),
        "reasoning": "".join(reasoning),
        "usage": usage or {},
        "finish_reason": finish_reason,
    }


def gen_text_req(text: str, max_tokens: int, ignore_eos: bool = True, timeout: float = 180.0) -> dict:
    payload = {
        "text": text,
        "sampling_params": {
            "temperature": 0.0,
            "max_new_tokens": max_tokens,
            "min_new_tokens": max_tokens if ignore_eos else 1,
            "ignore_eos": ignore_eos,
        },
    }
    t0 = time.perf_counter()
    res = post_json("/generate", payload, timeout=timeout)
    dt = time.perf_counter() - t0
    mi = res.get("meta_info", {})
    return {
        "wall": dt,
        "prompt_tokens": int(mi.get("prompt_tokens", 0)),
        "completion_tokens": int(mi.get("completion_tokens", 0)),
        "text": res.get("text", ""),
        "e2e_latency": float(mi.get("e2e_latency", dt)),
    }


def make_salted_prompt(salt: int, target_tokens: int) -> str:
    # Approx 1-2 tokens per word segment; enough repeatable unique filler
    words = [f"tok{salt}_{i%97}" for i in range(max(16, int(target_tokens * 0.48)))]
    return "Reference log sequence: " + " ".join(words) + "\nSummarize the last entry briefly."


def run_correctness() -> None:
    print("\n=== 1. CORRECTNESS SUITE (temperature=0, seed=42) ===", flush=True)
    # 1.1 Arithmetic reasoning + reasoning parser check
    r1 = stream_chat(
        [{"role": "user", "content": "Compute 37 * 43 + 128 carefully. Give the exact integer answer."}],
        max_tokens=512,
        extra={"seed": 42},
    )
    print(f"[C1 Arithmetic] finish={r1['finish_reason']} usage={r1['usage']} ttft={r1['ttft']*1e3:.1f}ms total={r1['total']:.2f}s")
    print(f"  reasoning[:120]={r1['reasoning'][:120]!r}")
    print(f"  content={r1['content']!r}")
    assert "1719" in (r1["content"] + r1["reasoning"]), "Arithmetic answer 1719 missing!"

    # 1.2 Chinese factual QA (disable thinking for concise answer)
    r2 = stream_chat(
        [{"role": "user", "content": "用三句话简要解释什么是混合专家模型（MoE）以及它的主要优势。"}],
        max_tokens=256,
        extra={"seed": 42, "chat_template_kwargs": {"enable_thinking": False}},
    )
    print(f"[C2 Chinese QA] finish={r2['finish_reason']} usage={r2['usage']} total={r2['total']:.2f}s")
    print(f"  content={r2['content']!r}")
    assert len(r2["content"].strip()) > 20 and r2["finish_reason"] == "stop"

    # 1.3 Code generation
    r3 = stream_chat(
        [{"role": "user", "content": "Write a concise Python function `is_palindrome(s: str) -> bool` ignoring case and non-alphanumeric characters. Code only."}],
        max_tokens=256,
        extra={"seed": 42, "chat_template_kwargs": {"enable_thinking": False}},
    )
    print(f"[C3 Code Gen] finish={r3['finish_reason']} usage={r3['usage']} total={r3['total']:.2f}s")
    print(f"  content={r3['content']!r}")
    assert "def is_palindrome" in r3["content"] and r3["finish_reason"] == "stop"

    # 1.4 Mid-context needle recall (~3000 tokens exercising QSA + GDN + PLE)
    filler_unit = "The telemetry monitor recorded nominal temperature and nominal voltage across subsystem channels. "
    pre = filler_unit * 85
    post = filler_unit * 85
    needle = "CRITICAL_CALIBRATION_TOKEN_IS_ALPHA9472"
    prompt = f"{pre}\nRemember this exact calibration string: {needle}.\n{post}\nWhat is the exact calibration string mentioned above? Reply with the token only."
    r4 = stream_chat(
        [{"role": "user", "content": prompt}],
        max_tokens=128,
        extra={"seed": 42, "chat_template_kwargs": {"enable_thinking": False}},
    )
    print(f"[C4 Needle ~3K] finish={r4['finish_reason']} usage={r4['usage']} total={r4['total']:.2f}s")
    print(f"  content={r4['content']!r}")
    assert "ALPHA9472" in r4["content"], f"Needle recall failed: {r4['content']}"
    print("ALL CORRECTNESS CHECKS PASSED!", flush=True)


def run_benchmark() -> None:
    print("\n=== 2. BRIEF PERFORMANCE BENCHMARK ===", flush=True)
    # Warmup
    w = gen_text_req("Warmup prompt 0: say hello.", max_tokens=16, ignore_eos=True)
    print(f"[Warmup] prompt={w['prompt_tokens']} gen={w['completion_tokens']} wall={w['wall']:.2f}s", flush=True)

    # 2.1 Single-stream decode (bs=1, ~512 prompt, N=256)
    print("--- Single-stream decode (bs=1, ~512 prompt, N=256) ---", flush=True)
    for rep in range(2):
        salt = 1000 + rep
        txt = make_salted_prompt(salt, 512)
        # Measure TTFT + decode separately via streaming chat completions with max_tokens=256, min_tokens=256
        res = stream_chat(
            [{"role": "user", "content": txt}],
            max_tokens=256,
            extra={
                "min_tokens": 256,
                "ignore_eos": True,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout=180.0,
        )
        u = res["usage"]
        pt = int(u.get("prompt_tokens", 0))
        ct = int(u.get("completion_tokens", 0))
        dec_t = max(res["total"] - res["ttft"], 1e-6)
        dec_tps = max(ct - 1, 1) / dec_t
        tpot_ms = dec_t * 1e3 / max(ct - 1, 1)
        print(
            f"  [bs=1 rep={rep}] prompt={pt} gen={ct} TTFT={res['ttft']*1e3:.1f}ms "
            f"total={res['total']:.3f}s decode={dec_tps:.2f} tok/s (TPOT={tpot_ms:.2f} ms/tok)",
            flush=True,
        )

    # 2.2 Concurrent decode (bs=4, bs=8)
    for bs in (4, 8):
        prompts = [make_salted_prompt(2000 + bs * 100 + i, 512) for i in range(bs)]
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=bs) as ex:
            outs = list(ex.map(lambda p: gen_text_req(p, 256, ignore_eos=True, timeout=240.0), prompts))
        wall = time.perf_counter() - t0
        tot_gen = sum(o["completion_tokens"] for o in outs)
        tot_pt = sum(o["prompt_tokens"] for o in outs)
        agg_tps = tot_gen / wall
        per_req_tps = agg_tps / bs
        print(
            f"  [bs={bs} N=256] total_prompt={tot_pt} total_gen={tot_gen} wall={wall:.3f}s "
            f"agg_decode={agg_tps:.2f} tok/s (per_req={per_req_tps:.2f} tok/s)",
            flush=True,
        )

    # 2.3 Prefill throughput (T=2048 and T=4096, max_tokens=1, 3 salted repeats)
    print("--- Prefill throughput (max_tokens=1, salted unique prompts) ---", flush=True)
    for target_t in (2048, 4096):
        times = []
        pts = []
        for rep in range(3):
            txt = make_salted_prompt(5000 + target_t + rep, target_t)
            out = gen_text_req(txt, 1, ignore_eos=True, timeout=120.0)
            times.append(out["wall"])
            pts.append(out["prompt_tokens"])
        avg_t = sum(times) / len(times)
        avg_pt = sum(pts) / len(pts)
        print(
            f"  [Prefill target={target_t}] avg_prompt={avg_pt:.0f} tok avg_wall={avg_t:.3f}s "
            f"prefill={avg_pt/avg_t:.1f} tok/s (runs={[round(x,3) for x in times]})",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--correctness-only", action="store_true")
    ap.add_argument("--bench-only", action="store_true")
    args = ap.parse_args()
    if not args.bench_only:
        run_correctness()
    if not args.correctness_only:
        run_benchmark()


if __name__ == "__main__":
    main()
