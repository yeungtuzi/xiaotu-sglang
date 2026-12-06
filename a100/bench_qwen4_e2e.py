#!/usr/bin/env python3
"""E2E benchmark & quality/feature verification harness for Qwen4-35B-A3B on A100 GPU0 (:8701)."""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import statistics
import struct
import time
import urllib.request
import uuid
import zlib
from typing import Any, Dict, List, Optional


def _make_tiny_png_data_url() -> str:
    """Create a valid 16x16 red PNG data URL without external deps."""
    w, h = 16, 16
    raw = b"".join(b"\x00" + (b"\xff\x00\x00" * w) for _ in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    ihdr = struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def _build_opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def chat_stream(
    opener,
    url: str,
    api_key: str,
    model: str,
    messages: List[Dict[str, Any]],
    *,
    max_tokens: int = 256,
    temperature: float = 0.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if top_k is not None:
        payload["top_k"] = top_k
    if top_p is not None:
        payload["top_p"] = top_p
    if extra:
        payload.update(extra)

    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    first_t = None
    content_chunks: List[str] = []
    reasoning_chunks: List[str] = []
    usage = None
    with opener.open(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c_txt = delta.get("content") or ""
                r_txt = delta.get("reasoning_content") or ""
                if c_txt or r_txt:
                    if first_t is None:
                        first_t = time.perf_counter()
                    if c_txt:
                        content_chunks.append(c_txt)
                    if r_txt:
                        reasoning_chunks.append(r_txt)
    t1 = time.perf_counter()
    comp_tokens = int((usage or {}).get("completion_tokens", 0) or 0)
    prompt_tokens = int((usage or {}).get("prompt_tokens", 0) or 0)
    ttft = (first_t - t0) if first_t is not None else (t1 - t0)
    total = t1 - t0
    dec_s = max(total - ttft, 1e-6)
    dec_toks = max(comp_tokens - 1, 0)
    content = "".join(content_chunks)
    reasoning = "".join(reasoning_chunks)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": comp_tokens,
        "ttft_s": round(ttft, 4),
        "decode_s": round(dec_s, 4),
        "total_s": round(total, 4),
        "decode_tok_s": round(dec_toks / dec_s, 2) if dec_toks else 0.0,
        "out_tok_s": round(comp_tokens / total, 2),
        "reasoning_len": len(reasoning),
        "content_len": len(content),
        "text_preview": (reasoning[:120] + " | " + content[:200]) if reasoning else content[:300],
        "text_tail": content[-200:] if content else reasoning[-200:],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8701")
    ap.add_argument("--api-key-file", default="/home/user/lvllm/gateway/upstream.key")
    ap.add_argument("--model", default="Qwen4-35B-A3B")
    ap.add_argument("--salt", default=uuid.uuid4().hex[:8])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    with open(args.api_key_file, "r", encoding="utf-8") as f:
        api_key = f.read().strip()

    opener = _build_opener()
    no_think = {"chat_template_kwargs": {"enable_thinking": False}}

    # Warmup
    _ = chat_stream(
        opener, args.url, api_key, args.model,
        [{"role": "user", "content": f"Warmup {args.salt}: reply OK only."}],
        max_tokens=16, temperature=0.0, extra=no_think,
    )

    # Canonical single-stream workloads matching Thor benchmark
    p_code = (
        f"[ID:{args.salt}-code] Implement a thread-safe LRU cache in Python using "
        "collections.OrderedDict and threading.RLock with O(1) get and put, "
        "capacity validation, and 3 unit tests."
    )
    p_zh = (
        f"[ID:{args.salt}-zh] 请用清晰的中文分四点解释：为什么大语言模型在自回归解码阶段"
        "通常是内存带宽受限（memory-bandwidth bound），以及投机解码（MTP）如何改变这一瓶颈。"
    )
    p_math = (
        f"[ID:{args.salt}-math] Compute step by step: A factory produces 18 widgets per hour "
        "for the first 5 hours and 24 widgets per hour for the next 3 hours. If 15 widgets fail "
        "inspection and the rest are packed into boxes of 9, how many full boxes and leftover "
        "widgets are there? Give the exact numbers clearly at the end."
    )

    bs1_code = chat_stream(
        opener, args.url, api_key, args.model,
        [{"role": "user", "content": p_code}], max_tokens=256, temperature=0.0, extra=no_think,
    )
    bs1_zh = chat_stream(
        opener, args.url, api_key, args.model,
        [{"role": "user", "content": p_zh}], max_tokens=256, temperature=0.0, extra=no_think,
    )
    bs1_math = chat_stream(
        opener, args.url, api_key, args.model,
        [{"role": "user", "content": p_math}], max_tokens=256, temperature=0.0, extra=no_think,
    )

    # Concurrent decode bs=2, 4, 8
    concurrent_results: Dict[str, Any] = {}
    for bs in (2, 4, 8):
        msgs_list = [
            [{"role": "user", "content": f"[ID:{args.salt}-b{bs}-{i}-{uuid.uuid4().hex[:6]}] Write a thorough technical analysis of GPU HBM2 memory hierarchy, warp occupancy, Tensor Core tiles, and CUDA Graph replay bottlenecks."}]
            for i in range(bs)
        ]
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=bs) as ex:
            futs = [
                ex.submit(
                    chat_stream, opener, args.url, api_key, args.model, m,
                    max_tokens=160, temperature=0.0, extra=no_think,
                )
                for m in msgs_list
            ]
            res = [f.result() for f in futs]
        wall = time.perf_counter() - t0
        max_dec = max(r["decode_s"] for r in res)
        agg_dec = sum(max(r["completion_tokens"] - 1, 0) for r in res) / max(max_dec, 1e-6)
        concurrent_results[f"bs{bs}"] = {
            "wall_s": round(wall, 4),
            "per_stream_decode_med": round(statistics.median(r["decode_tok_s"] for r in res), 2),
            "agg_decode_tok_s": round(agg_dec, 2),
            "mean_ttft_s": round(sum(r["ttft_s"] for r in res) / bs, 4),
            "total_completion_tokens": sum(r["completion_tokens"] for r in res),
        }

    # Cold prefill 1K and ~4K + 3K needle recall
    filler_3k = (
        "NVIDIA A100 PCIe 40GB has 108 SMs, 40 MB L2 cache, and 1555 GB/s HBM2 bandwidth across SM80. "
    ) * 145
    p_needle = (
        f"[ID:{args.salt}-needle]\n{filler_3k}\n"
        "Question: Based only on the text above, state the number of SMs, L2 cache size, and HBM2 bandwidth in one sentence."
    )
    pf_needle = chat_stream(
        opener, args.url, api_key, args.model,
        [{"role": "user", "content": p_needle}], max_tokens=48, temperature=0.0, extra=no_think,
    )

    # Feature & stochastic sampling checks
    stochastic_res = chat_stream(
        opener, args.url, api_key, args.model,
        [{"role": "user", "content": f"[ID:{args.salt}-stoch] Explain quicksort in 4 bullet points cleanly."}],
        max_tokens=160, temperature=1.0, top_k=20, top_p=0.95, extra=no_think,
    )
    think_on = chat_stream(
        opener, args.url, api_key, args.model,
        [{"role": "user", "content": f"[ID:{args.salt}-think-on] What is 27 * 43?"}],
        max_tokens=160, temperature=0.0, extra={"chat_template_kwargs": {"enable_thinking": True}},
    )
    think_off = chat_stream(
        opener, args.url, api_key, args.model,
        [{"role": "user", "content": f"[ID:{args.salt}-think-off] What is 27 * 43? Reply with number only."}],
        max_tokens=32, temperature=0.0, extra=no_think,
    )
    vision_res = chat_stream(
        opener, args.url, api_key, args.model,
        [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": _make_tiny_png_data_url()}},
                {"type": "text", "text": f"[ID:{args.salt}-vis] What dominant color is this solid image? Reply in 5 words max."},
            ],
        }],
        max_tokens=32, temperature=0.0, extra=no_think,
    )

    math_txt = (bs1_math["text_preview"] + " " + bs1_math["text_tail"]).lower()
    needle_txt = pf_needle["text_preview"].lower()
    checks = {
        "math_ok": ("16" in math_txt and "3" in math_txt),
        "needle_ok": ("108" in needle_txt and "40" in needle_txt and "1555" in needle_txt),
        "stochastic_ok": stochastic_res["completion_tokens"] > 20,
        "think_on_ok": think_on["reasoning_len"] > 0,
        "think_off_ok": think_off["reasoning_len"] == 0 and "1161" in (think_off["text_preview"] + think_off["text_tail"]),
        "vision_ok": "red" in vision_res["text_preview"].lower() or "红" in vision_res["text_preview"],
    }

    out = {
        "url": args.url,
        "salt": args.salt,
        "bs1_code": bs1_code,
        "bs1_zh": bs1_zh,
        "bs1_math": bs1_math,
        "concurrent": concurrent_results,
        "needle_prefill": {
            "prompt_tokens": pf_needle["prompt_tokens"],
            "ttft_s": pf_needle["ttft_s"],
            "prefill_tok_s": round(pf_needle["prompt_tokens"] / max(pf_needle["ttft_s"], 1e-6), 1),
            "text_preview": pf_needle["text_preview"],
        },
        "stochastic": stochastic_res,
        "think_on": {"reasoning_len": think_on["reasoning_len"], "completion_tokens": think_on["completion_tokens"], "decode_tok_s": think_on["decode_tok_s"]},
        "think_off": {"reasoning_len": think_off["reasoning_len"], "text": think_off["text_preview"]},
        "vision": {"text": vision_res["text_preview"], "ttft_s": vision_res["ttft_s"]},
        "checks": checks,
    }
    txt = json.dumps(out, ensure_ascii=False, indent=2)
    print(txt)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(txt)


if __name__ == "__main__":
    main()
